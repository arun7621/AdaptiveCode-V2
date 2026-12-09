from __future__ import annotations

import streamlit as st

from services.research_loader import list_available_figures
from views.ui_components import render_empty_state, render_page_header


def render_figures_gallery_view(student: dict | None = None) -> None:
    render_page_header(
        "Publication Research Figures Gallery (300 DPI)",
        "Direct viewer and PNG exporter for the twelve finalized figures generated from the frozen Phase 4 benchmark.",
        badge_text="Benchmark Figures Gallery",
    )

    items = list_available_figures()
    existing = [it for it in items if it["exists"]]
    missing = [it for it in items if not it["exists"]]

    if not existing:
        render_empty_state(
            "No Benchmark Figures Found",
            "No PNG figures were found in `results/v2/final_benchmark/figures/`. Run `python -m research.v2_final_benchmark` to generate them.",
        )
        return

    if missing:
        st.warning(f"{len(missing)} figure(s) are missing from disk and skipped.")

    view_mode = st.radio(
        "Gallery Layout:",
        options=["Single Focused Figure View", "Two-Column All Figures Grid"],
        horizontal=True,
        key="fig_gallery_layout",
    )

    if view_mode == "Single Focused Figure View":
        titles = [it["title"] for it in existing]
        sel_title = st.selectbox("Select Figure:", options=titles, key="fig_gallery_single_select")
        chosen = next(it for it in existing if it["title"] == sel_title)
        st.markdown(f"**{chosen['title']}**")
        st.caption(f"{chosen['caption']} (`{chosen['filename']}`, {chosen['size_kb']} KB)")
        raw_bytes = chosen["path"].read_bytes()
        st.image(raw_bytes, use_container_width=True)
        st.download_button(
            f"Download {chosen['filename']} (300 DPI PNG)",
            data=raw_bytes,
            file_name=chosen["filename"],
            mime="image/png",
        )
    else:
        for i in range(0, len(existing), 2):
            cols = st.columns(2, gap="large")
            for j in range(2):
                if i + j >= len(existing):
                    continue
                item = existing[i + j]
                with cols[j]:
                    st.markdown(f"**{item['title']}**")
                    st.caption(item["caption"])
                    raw_bytes = item["path"].read_bytes()
                    st.image(raw_bytes, use_container_width=True)
                    st.download_button(
                        "Download PNG (300 DPI)",
                        data=raw_bytes,
                        file_name=item["filename"],
                        mime="image/png",
                        key=f"dl_{item['filename']}",
                        use_container_width=True,
                    )
                    st.divider()
