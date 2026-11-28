"""ClusterFlow Results & Similarity Search UI (Streamlit)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

# Ensure repository root is importable when running `streamlit run ui/app.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.clustering import DEFAULT_EPS, DEFAULT_MIN_SAMPLES  # noqa: E402
from contracts.vector_store import VectorStoreError  # noqa: E402
from ui.data import (  # noqa: E402
    build_image_url_map,
    evaluate_job_clusters,
    fetch_all_job_images,
    fetch_job_detail,
    fetch_job_results,
    fetch_jobs,
    load_qdrant_job_points,
    pair_cosine_similarity,
    preview_dbscan_on_points,
    resolve_api_url,
    resolve_ui_qdrant_url,
    search_similar_by_image,
)


def _format_silhouette(score: float | None, note: str | None) -> tuple[str, str | None]:
    if score is None:
        return "N/A", note or "Undefined for current clustering"
    return f"{score:.4f}", None


def _render_image_grid(
    items: list[dict],
    url_map: dict[str, str],
    *,
    columns_per_row: int = 4,
) -> None:
    if not items:
        st.info("No images in this group.")
        return
    for start in range(0, len(items), columns_per_row):
        cols = st.columns(columns_per_row)
        for col, item in zip(cols, items[start : start + columns_per_row]):
            image_id = str(item.get("image_id", ""))
            filename = str(item.get("filename") or image_id)
            cluster_id = item.get("cluster_id")
            url = url_map.get(image_id)
            with col:
                if url:
                    st.image(url, use_container_width=True)
                st.caption(f"{filename}\n`{image_id[:8]}...` | cluster: `{cluster_id}`")


def main() -> None:
    st.set_page_config(
        page_title="ClusterFlow — Clustering & Similarity Search",
        layout="wide",
    )
    st.title("ClusterFlow — Clustering & Similarity Search")
    st.caption(
        "Inspect job clusters, DBSCAN outliers, Silhouette evaluation, and Qdrant cosine similarity search."
    )

    with st.sidebar:
        st.header("Connections")
        api_url = st.text_input("FastAPI URL", value=resolve_api_url())
        qdrant_url = st.text_input("Qdrant URL", value=resolve_ui_qdrant_url())
        if st.button("Refresh data", use_container_width=True):
            st.rerun()

    try:
        with st.spinner("Loading jobs from ClusterFlow API..."):
            jobs = fetch_jobs(api_url)
    except (httpx.HTTPError, OSError) as exc:
        st.error(
            f"Could not reach ClusterFlow API at `{api_url}`: {exc}. "
            "Make sure the Docker Compose stack or FastAPI server is running."
        )
        return

    if not jobs:
        st.info("No jobs found yet. Create a job and upload images via the API first.")
        return

    job_options = {
        f"{job.get('name') or 'unnamed'} ({str(job['job_id'])[:8]}...) — {job['status']} [{job['total_images']} imgs]": str(
            job["job_id"]
        )
        for job in jobs
    }
    selected_label = st.selectbox("Select Job", options=list(job_options.keys()))
    job_id = job_options[selected_label]

    try:
        with st.spinner("Loading job metadata and Qdrant embeddings..."):
            job_detail = fetch_job_detail(api_url, job_id)
            api_images = fetch_all_job_images(api_url, job_id)
            api_results, results_note = fetch_job_results(api_url, job_id)
            qdrant_points, qdrant_note = load_qdrant_job_points(qdrant_url, job_id, with_vectors=True)
    except (httpx.HTTPError, OSError) as exc:
        st.error(f"Failed to load job details from `{api_url}`: {exc}")
        return

    url_map = build_image_url_map(api_url, api_images, api_results)
    summary = evaluate_job_clusters(api_images, qdrant_points)

    # Top-level job & clustering metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Job Status", str(job_detail.get("status", "unknown")))
    c2.metric("Total Images", int(job_detail.get("total_images", 0)))
    c3.metric("Clusters (excl. outliers)", int(summary["num_clusters"]))
    c4.metric("Outliers (-1)", int(summary["noise_count"]))
    sil_text, sil_note = _format_silhouette(summary["silhouette_score"], summary["silhouette_note"])
    c5.metric("Silhouette Score", sil_text)

    if job_detail.get("status") != "completed":
        st.progress(min(1.0, max(0.0, float(job_detail.get("percent_complete", 0.0)) / 100.0)))
        if results_note:
            st.info(f"Job status note: {results_note}")
    if sil_note:
        st.caption(f"Silhouette note: {sil_note}")
    if qdrant_note:
        st.warning(qdrant_note)

    tab_clusters, tab_search = st.tabs(["Cluster Assignments & Outliers", "Similarity Search"])

    with tab_clusters:
        if not api_images and not qdrant_points:
            st.info("This job has no uploaded or processed images yet.")
        else:
            cluster_sizes = summary["cluster_sizes"]
            if cluster_sizes or summary["noise_count"] > 0:
                chart_rows = [
                    {"Cluster": f"Cluster {cid}", "Images": count}
                    for cid, count in cluster_sizes.items()
                ]
                if summary["noise_count"] > 0:
                    chart_rows.append({"Cluster": "Outliers (-1)", "Images": summary["noise_count"]})
                df_sizes = pd.DataFrame(chart_rows)
                left, right = st.columns([2, 1])
                with left:
                    st.subheader("Cluster Size Distribution")
                    st.bar_chart(df_sizes.set_index("Cluster"))
                with right:
                    st.subheader("Counts")
                    st.dataframe(df_sizes, use_container_width=True, hide_index=True)

            # Build merged item list for display
            q_by_id = {str(pt.get("image_id")): pt for pt in qdrant_points if pt.get("image_id")}
            display_items = []
            for img in api_images:
                img_id = str(img["image_id"])
                cid = img.get("cluster_id")
                if cid is None and img_id in q_by_id:
                    cid = q_by_id[img_id].get("cluster_id")
                display_items.append(
                    {
                        "image_id": img_id,
                        "filename": img.get("filename", img_id),
                        "status": img.get("status"),
                        "cluster_id": cid,
                    }
                )
            if not display_items:
                for pt in qdrant_points:
                    img_id = str(pt.get("image_id", ""))
                    display_items.append(
                        {
                            "image_id": img_id,
                            "filename": img_id,
                            "status": "qdrant",
                            "cluster_id": pt.get("cluster_id"),
                        }
                    )

            unassigned = [item for item in display_items if item["cluster_id"] is None]
            outliers = [item for item in display_items if item["cluster_id"] == -1]
            clustered = [
                item
                for item in display_items
                if isinstance(item["cluster_id"], int) and item["cluster_id"] >= 0
            ]

            if unassigned:
                st.info(
                    f"{len(unassigned)} image(s) do not have a cluster assignment yet "
                    "(waiting for worker clustering)."
                )

            available_clusters = sorted({int(item["cluster_id"]) for item in clustered})
            if available_clusters:
                selected_cluster = st.selectbox(
                    "Browse Cluster",
                    options=["All clusters"] + [f"Cluster {cid}" for cid in available_clusters],
                )
                if selected_cluster == "All clusters":
                    for cid in available_clusters:
                        group_items = [item for item in clustered if item["cluster_id"] == cid]
                        st.markdown(f"#### Cluster {cid} ({len(group_items)} images)")
                        _render_image_grid(group_items, url_map)
                else:
                    target_cid = int(selected_cluster.replace("Cluster ", ""))
                    group_items = [item for item in clustered if item["cluster_id"] == target_cid]
                    st.markdown(f"#### Cluster {target_cid} ({len(group_items)} images)")
                    _render_image_grid(group_items, url_map)

            st.markdown(f"#### Outliers / Noise (`cluster_id = -1`, {len(outliers)} images)")
            if outliers:
                _render_image_grid(outliers, url_map)
            else:
                st.caption("No outlier images detected for this job.")

            if qdrant_points:
                with st.expander("Interactive DBSCAN Parameter Preview (read-only on Qdrant vectors)"):
                    p_col1, p_col2 = st.columns(2)
                    eps_val = p_col1.slider("eps (cosine distance)", 0.01, 1.0, float(DEFAULT_EPS), 0.01)
                    min_samples_val = p_col2.slider("min_samples", 1, 10, int(DEFAULT_MIN_SAMPLES), 1)
                    preview = preview_dbscan_on_points(
                        qdrant_points,
                        eps=eps_val,
                        min_samples=min_samples_val,
                    )
                    p_summary = preview["summary"]
                    p_sil, p_note = _format_silhouette(
                        p_summary["silhouette_score"], p_summary["silhouette_note"]
                    )
                    st.write(
                        {
                            "num_clusters": p_summary["num_clusters"],
                            "noise_count": p_summary["noise_count"],
                            "cluster_sizes": p_summary["cluster_sizes"],
                            "silhouette_score": p_sil,
                            "note": p_note,
                        }
                    )

    with tab_search:
        vector_points = [
            pt for pt in qdrant_points if isinstance(pt.get("vector"), list) and pt.get("vector")
        ]
        if not vector_points:
            st.info(
                "Similarity search requires stored embedding vectors in Qdrant for this job. "
                "Once embeddings are stored in Qdrant `embeddings`, you can query similar images here."
            )
        else:
            name_by_id = {str(img["image_id"]): img.get("filename", str(img["image_id"])) for img in api_images}
            query_options = {
                f"{name_by_id.get(str(pt['image_id']), str(pt['image_id']))} ({str(pt['image_id'])[:8]}...)": pt
                for pt in vector_points
            }
            q_col1, q_col2, q_col3 = st.columns([3, 1, 1])
            chosen_key = q_col1.selectbox("Query Image", options=list(query_options.keys()))
            top_k = q_col2.number_input("Top K", min_value=1, max_value=50, value=5, step=1)
            scope_job = q_col3.checkbox("Filter to this job", value=True)

            query_point = query_options[chosen_key]
            query_id = str(query_point["image_id"])
            if query_id in url_map:
                st.image(url_map[query_id], caption=f"Query: {chosen_key}", width=220)

            try:
                matches = search_similar_by_image(
                    qdrant_url,
                    query_point["vector"],
                    top_k=int(top_k),
                    job_id=job_id if scope_job else None,
                )
            except (VectorStoreError, httpx.HTTPError, OSError, ValueError) as exc:
                st.error(f"Similarity search failed: {exc}")
                matches = []

            if not matches:
                st.info("No matching images returned from Qdrant.")
            else:
                st.subheader("Ranked Similarity Results")
                rows = []
                for rank, match in enumerate(matches, start=1):
                    mid = str(match.get("image_id", ""))
                    rows.append(
                        {
                            "Rank": rank,
                            "Image ID": mid,
                            "Filename": name_by_id.get(mid, mid),
                            "Cosine Score": round(float(match.get("score", 0.0)), 6),
                            "Cluster ID": match.get("cluster_id"),
                            "Job ID": match.get("job_id"),
                            "MinIO Key": match.get("minio_key"),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                cols = st.columns(min(4, len(matches)))
                for idx, match in enumerate(matches[:8]):
                    mid = str(match.get("image_id", ""))
                    with cols[idx % len(cols)]:
                        if mid in url_map:
                            st.image(url_map[mid], use_container_width=True)
                        st.caption(
                            f"#{idx + 1} | score: `{float(match.get('score', 0.0)):.4f}`\n"
                            f"{name_by_id.get(mid, mid)} (cluster `{match.get('cluster_id')}`)"
                        )

            if len(vector_points) >= 2:
                with st.expander("Pairwise Cosine Similarity Calculator"):
                    keys = list(query_options.keys())
                    c_left, c_right = st.columns(2)
                    first_k = c_left.selectbox("Image A", options=keys, index=0, key="pair_a")
                    second_k = c_right.selectbox("Image B", options=keys, index=min(1, len(keys) - 1), key="pair_b")
                    sim = pair_cosine_similarity(
                        query_options[first_k]["vector"],
                        query_options[second_k]["vector"],
                    )
                    st.metric("Exact Cosine Similarity", f"{sim:.6f}")


if __name__ == "__main__":
    main()
