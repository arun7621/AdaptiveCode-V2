from __future__ import annotations

import html
from typing import Any

import streamlit as st

NAVY_DARK = "#0F172A"
NAVY_MID = "#1E293B"
INDIGO = "#4F46E5"
INDIGO_LIGHT = "#EEF2FF"
SLATE_BG = "#F8FAFC"
BORDER_COLOR = "#E2E8F0"
TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#475569"

CLOUD_STORAGE_DISCLOSURE = (
    "Cloud Persistence Notice: When hosted on Streamlit Community Cloud, local SQLite storage "
    "(`database/adaptivecode.db`) runs inside an ephemeral container filesystem and is NOT "
    "guaranteed to persist across app restarts, sleep cycles, or redeployments. Public Examiner "
    "Demo sessions are isolated per browser session so concurrent visitors cannot reset or "
    "modify another visitor's learning history."
)

CODEWORKOUT_REDISTRIBUTION_NOTICE = (
    "Dataset Redistribution Notice: Raw and derived row-level CodeWorkout interaction CSVs "
    "(`codeworkout_*_attempts.csv`) are intentionally excluded from this public deployment "
    "repository to respect PSLC DataShop / CSEDM Data Challenge access restrictions. All "
    "aggregate cohort compatibility metrics, eight-model benchmark results, statistical tests, "
    "ablations, computational costs, and 12 publication figures remain fully available."
)


def inject_custom_css() -> None:
    """Apply clean educational SaaS styling across AdaptiveCode V2."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {SLATE_BG};
            color: {TEXT_PRIMARY};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {NAVY_DARK};
            color: #F8FAFC;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}
        section[data-testid="stSidebar"] div.stButton > button {{
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            background-color: transparent;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 8px;
            padding: 0.42rem 0.75rem;
            font-size: 0.88rem;
            font-weight: 500;
            color: #CBD5E1;
            margin-bottom: 0.12rem;
        }}
        section[data-testid="stSidebar"] div.stButton > button:hover {{
            background-color: rgba(79, 70, 229, 0.25);
            border-color: rgba(129, 140, 248, 0.5);
            color: #FFFFFF;
        }}
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, {INDIGO} 0%, #4338CA 100%);
            border-color: #6366F1;
            color: #FFFFFF;
            font-weight: 600;
        }}
        .ac-nav-section {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #94A3B8 !important;
            margin: 0.75rem 0 0.3rem 0.15rem;
        }}
        .ac-header {{
            background: linear-gradient(135deg, {NAVY_DARK} 0%, #1E3A8A 60%, {INDIGO} 100%);
            color: #FFFFFF;
            padding: 1.3rem 1.55rem;
            border-radius: 14px;
            margin-bottom: 1.15rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
        }}
        .ac-header h1 {{
            margin: 0;
            font-size: 1.6rem;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .ac-header p {{
            margin: 0.35rem 0 0 0;
            font-size: 0.94rem;
            color: #CBD5E1;
        }}
        .ac-card {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_COLOR};
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }}
        .ac-kpi-card {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_COLOR};
            border-left: 4px solid {INDIGO};
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
            min-height: 108px;
        }}
        .ac-kpi-label {{
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: {TEXT_MUTED};
            margin-bottom: 0.25rem;
            word-break: normal;
            overflow-wrap: break-word;
        }}
        .ac-kpi-value {{
            font-size: 1.32rem;
            font-weight: 700;
            color: {NAVY_DARK};
            line-height: 1.25;
            word-break: normal;
            overflow-wrap: break-word;
        }}
        .ac-kpi-sub {{
            font-size: 0.80rem;
            color: {TEXT_MUTED};
            margin-top: 0.25rem;
            word-break: normal;
            overflow-wrap: break-word;
        }}
        .ac-badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }}
        .ac-badge-indigo {{
            background-color: {INDIGO_LIGHT};
            color: #3730A3;
            border: 1px solid #C7D2FE;
        }}
        .ac-badge-easy {{
            background-color: #DCFCE7;
            color: #166534;
            border: 1px solid #BBF7D0;
        }}
        .ac-badge-medium {{
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }}
        .ac-badge-hard {{
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FECACA;
        }}
        .ac-badge-navy {{
            background-color: #E2E8F0;
            color: #0F172A;
            border: 1px solid #CBD5E1;
        }}
        .ac-reason-box {{
            background-color: #EEF2FF;
            border: 1px solid #C7D2FE;
            border-left: 4px solid {INDIGO};
            border-radius: 10px;
            padding: 0.85rem 1rem;
            color: #1E1B4B;
            font-size: 0.92rem;
            margin-bottom: 1rem;
        }}
        .ac-disclosure {{
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #334155;
            border-radius: 10px;
            padding: 0.8rem 1rem;
            color: #1E293B;
            font-size: 0.88rem;
            margin-bottom: 0.9rem;
        }}
        .ac-empty {{
            background-color: #FFFFFF;
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 1.6rem;
            text-align: center;
            color: {TEXT_MUTED};
            margin: 0.75rem 0;
        }}
        .ac-progress-track {{
            width: 100%;
            height: 10px;
            background-color: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.35rem;
        }}
        .ac-progress-fill {{
            height: 100%;
            border-radius: 999px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge_text: str | None = None) -> None:
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    badge_html = (
        f'<span style="background: rgba(255,255,255,0.16); color: #fff; padding: 0.2rem 0.65rem; '
        f'border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-bottom: 0.45rem; '
        f'display: inline-block;">{html.escape(badge_text)}</span><br/>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="ac-header">
            {badge_html}
            <h1>{safe_title}</h1>
            <p>{safe_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="ac-kpi-card">
            <div class="ac-kpi-label">{html.escape(label)}</div>
            <div class="ac-kpi-value">{html.escape(value)}</div>
            <div class="ac-kpi-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclosure_box(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="ac-disclosure">
            <strong>{html.escape(title)}:</strong> {html.escape(body)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def mastery_color(mastery: float) -> str:
    if mastery >= 0.75:
        return "#16A34A"
    if mastery >= 0.40:
        return "#4F46E5"
    return "#D97706"


def render_mastery_bar(
    topic: str,
    mastery: float,
    diagnostic_initial: float | None = None,
    attempts: int | None = None,
) -> None:
    pct = round(mastery * 100, 1)
    color = mastery_color(mastery)
    meta_parts = []
    if diagnostic_initial is not None:
        meta_parts.append(f"Diagnostic Init: {round(diagnostic_initial * 100, 1)}%")
    if attempts is not None:
        meta_parts.append(f"Attempts: {attempts}")
    meta_str = " | ".join(meta_parts)

    st.markdown(
        f"""
        <div style="margin-bottom: 0.85rem;">
            <div style="display:flex; justify-content:space-between; align-items:baseline;">
                <span style="font-weight:600; color:{NAVY_DARK}; font-size:0.95rem;">{html.escape(topic)}</span>
                <span style="font-weight:700; color:{color}; font-size:0.95rem;">{pct:.1f}%</span>
            </div>
            <div class="ac-progress-track">
                <div class="ac-progress-fill" style="width:{min(max(pct, 0), 100)}%; background-color:{color};"></div>
            </div>
            {f'<div style="font-size:0.78rem; color:{TEXT_MUTED}; margin-top:0.2rem;">{html.escape(meta_str)}</div>' if meta_str else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_question_card(question: dict[str, Any], show_meta: bool = True) -> None:
    topic = str(question["topic"])
    diff = str(question["difficulty"])
    qtype = str(question["question_type"])
    qid = str(question["question_id"])
    diff_cls = {
        "Easy": "ac-badge-easy",
        "Medium": "ac-badge-medium",
        "Hard": "ac-badge-hard",
    }.get(diff, "ac-badge-navy")

    badges_html = ""
    if show_meta:
        badges_html = (
            f'<div style="margin-bottom:0.7rem;">'
            f'<span class="ac-badge ac-badge-indigo">{html.escape(topic)}</span>'
            f'<span class="ac-badge {diff_cls}">{html.escape(diff)}</span>'
            f'<span class="ac-badge ac-badge-navy">{html.escape(qtype)}</span>'
            f'<span class="ac-badge ac-badge-navy">ID: {html.escape(qid)}</span>'
            f"</div>"
        )

    st.markdown(
        f"""
        <div class="ac-card">
            {badges_html}
            <div style="font-size:1.05rem; font-weight:600; color:{NAVY_DARK}; line-height:1.5;">
                {html.escape(str(question["question_text"]))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    code = str(question.get("code_snippet") or "").strip()
    if code:
        st.code(code, language="java")


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f"""
        <div class="ac-empty">
            <div style="font-weight:700; font-size:1.02rem; color:{NAVY_DARK}; margin-bottom:0.35rem;">
                {html.escape(title)}
            </div>
            <div style="font-size:0.92rem; max-width:560px; margin:0 auto;">
                {html.escape(message)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
