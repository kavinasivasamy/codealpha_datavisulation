"""
app.py
VIZSTORY - DATA VISUALIZATION & STORYTELLING STUDIO
Tagline: "See the Data. Discover the Story. Make Better Decisions."

Main Streamlit application orchestrating:
1. Data Import Center
2. Data Exploration Workspace
3. Visualization Studio
4. Interactive Analytics Dashboard
5. Data Storytelling Module
6. Comparison & Insights
7. Report Generation
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import (
    apply_dashboard_filters,
    build_category_comparison_figure,
    build_distribution_figure,
    build_relationship_figure,
    build_trend_figure,
    compute_dashboard_kpis,
    pick_default_columns,
)
from data_explorer import (
    classify_columns,
    compute_categorical_summary,
    compute_correlation_analysis,
    compute_missing_distribution,
    compute_numerical_summary,
    detect_dataset_patterns,
    get_column_schema,
)
from data_loader import (
    DatasetMetadata,
    discover_local_datasets,
    ensure_directories,
    get_excel_sheet_names,
    handle_missing_and_duplicates,
    load_dataset_from_bytes,
    load_dataset_from_path,
)
from report_generator import generate_html_report, generate_pdf_report
from storytelling import (
    build_category_comparison_table,
    build_numerical_comparison_table,
    generate_data_story,
)
from visualization_engine import (
    AGGREGATIONS,
    CHART_TYPES,
    PALETTES,
    ChartSpec,
    build_matplotlib_chart,
    build_plotly_chart,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VizStory — Data Visualization & Storytelling Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_directories()

NAV_ITEMS = [
    ("Data Import Center", "📥"),
    ("Data Exploration", "🔬"),
    ("Visualization Studio", "🎨"),
    ("Analytics Dashboard", "📈"),
    ("Data Storytelling", "📖"),
    ("Comparison & Insights", "⚖️"),
    ("Report Generator", "📄"),
]


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "datasets": {},          # name -> {"df": DataFrame, "raw_df": DataFrame, "meta": DatasetMetadata}
        "active_dataset": None,
        "theme_mode": "dark",
        "pinned_charts": [],     # list of {"title": str, "png_bytes": bytes, "caption": str}
        "nav_page": "Data Import Center",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Auto-load the default Web-Scraped sample dataset on first launch for immediate exploration
    if not st.session_state["datasets"]:
        local_sets = discover_local_datasets()
        if local_sets:
            # Prefer web_scraped sample first if present
            preferred_key = next(
                (k for k in local_sets if "scraped" in k.lower()),
                next(iter(local_sets)),
            )
            info = local_sets[preferred_key]
            try:
                df, meta = load_dataset_from_path(
                    info["path"],
                    source_type=info["source_type"],
                    smart_clean=True,
                )
                st.session_state["datasets"][meta.name] = {
                    "df": df,
                    "raw_df": df.copy(),
                    "meta": meta,
                }
                st.session_state["active_dataset"] = meta.name
            except Exception:
                pass


_init_session_state()


# ---------------------------------------------------------------------------
# Styling (Modern Dark Navy & Optional Light Mode)
# ---------------------------------------------------------------------------
def inject_custom_css(theme_mode: str) -> None:
    if theme_mode == "light":
        bg_main = "#F8FAFC"
        bg_card = "#FFFFFF"
        bg_sidebar = "#F1F5F9"
        text_primary = "#0F172A"
        text_muted = "#475569"
        border = "#E2E8F0"
        hero_grad = "linear-gradient(135deg, #EEF2FF 0%, #E0E7FF 50%, #F0F9FF 100%)"
        kpi_shadow = "0 4px 18px rgba(15, 23, 42, 0.06)"
    else:
        bg_main = "#070B14"
        bg_card = "#0F172A"
        bg_sidebar = "#0B1120"
        text_primary = "#F1F5F9"
        text_muted = "#94A3B8"
        border = "#1E293B"
        hero_grad = "linear-gradient(135deg, rgba(99,102,241,0.18) 0%, rgba(59,130,246,0.10) 55%, rgba(139,92,246,0.14) 100%)"
        kpi_shadow = "0 8px 24px rgba(0, 0, 0, 0.35)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        }}
        .stApp {{
            background-color: {bg_main};
            color: {text_primary};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border};
        }}
        .viz-hero {{
            background: {hero_grad};
            border: 1px solid {border};
            border-radius: 16px;
            padding: 22px 26px;
            margin-bottom: 20px;
        }}
        .viz-badge {{
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #818CF8;
            background: rgba(99, 102, 241, 0.14);
            border: 1px solid rgba(129, 140, 248, 0.35);
            padding: 4px 10px;
            border-radius: 999px;
            margin-bottom: 8px;
        }}
        .viz-hero h1 {{
            margin: 2px 0 4px 0;
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {text_primary};
        }}
        .viz-hero p {{
            margin: 0;
            color: {text_muted};
            font-size: 0.94rem;
        }}
        .kpi-card {{
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: {kpi_shadow};
            transition: transform 0.15s ease, border-color 0.15s ease;
            height: 100%;
        }}
        .kpi-card:hover {{
            border-color: #6366F1;
            transform: translateY(-2px);
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_muted};
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: 1.48rem;
            font-weight: 700;
            color: {text_primary};
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: #818CF8;
            margin-top: 6px;
            font-weight: 500;
        }}
        .story-card {{
            background: {bg_card};
            border: 1px solid {border};
            border-left: 4px solid #6366F1;
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: {kpi_shadow};
        }}
        .story-q {{
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #38BDF8;
            margin-bottom: 4px;
        }}
        .story-headline {{
            font-size: 1.12rem;
            font-weight: 700;
            color: {text_primary};
            margin-bottom: 8px;
        }}
        .story-body {{
            font-size: 0.93rem;
            color: {text_muted};
            line-height: 1.55;
        }}
        .pattern-pill {{
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            padding: 2px 8px;
            border-radius: 999px;
            background: rgba(59, 130, 246, 0.16);
            color: #60A5FA;
            border: 1px solid rgba(59, 130, 246, 0.35);
            margin-bottom: 6px;
        }}
        .section-title {{
            font-size: 1.08rem;
            font-weight: 700;
            color: {text_primary};
            margin: 14px 0 8px 0;
            padding-left: 10px;
            border-left: 3px solid #8B5CF6;
        }}
        div[data-testid="stMetric"] {{
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 12px 14px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="viz-hero">
            <div class="viz-badge">{badge}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _fmt_kpi(val: Optional[float]) -> str:
    if val is None or pd.isna(val):
        return "—"
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:,.2f}M"
    if abs(val) >= 1_000:
        return f"{val:,.1f}"
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:,.2f}"


def get_active_entry() -> Optional[Dict[str, Any]]:
    active_name = st.session_state.get("active_dataset")
    datasets = st.session_state.get("datasets", {})
    if active_name and active_name in datasets:
        return datasets[active_name]
    return None


def _register_dataset(df: pd.DataFrame, meta: DatasetMetadata) -> None:
    st.session_state["datasets"][meta.name] = {
        "df": df,
        "raw_df": df.copy(),
        "meta": meta,
    }
    st.session_state["active_dataset"] = meta.name


# ---------------------------------------------------------------------------
# Sidebar Navigation & Global Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 4px 0 12px 0;">
            <div style="font-size:1.35rem;font-weight:800;letter-spacing:-0.02em;
                background: linear-gradient(90deg,#818CF8,#38BDF8,#A855F7);
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                VIZSTORY STUDIO
            </div>
            <div style="font-size:0.75rem;color:#94A3B8;margin-top:2px;">
                See the Data. Discover the Story.<br/>Make Better Decisions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    nav_labels = [f"{icon}  {name}" for name, icon in NAV_ITEMS]
    current_idx = next(
        (i for i, (name, _) in enumerate(NAV_ITEMS) if name == st.session_state["nav_page"]),
        0,
    )
    selected_nav = st.radio("Workspace", nav_labels, index=current_idx, label_visibility="collapsed")
    st.session_state["nav_page"] = selected_nav.split("  ", 1)[1]

    st.divider()

    # Active Dataset Switcher
    loaded_names = list(st.session_state["datasets"].keys())
    if loaded_names:
        cur_ds_idx = (
            loaded_names.index(st.session_state["active_dataset"])
            if st.session_state["active_dataset"] in loaded_names
            else 0
        )
        chosen_ds = st.selectbox("Active Dataset", loaded_names, index=cur_ds_idx)
        st.session_state["active_dataset"] = chosen_ds
        entry = st.session_state["datasets"][chosen_ds]
        df_cur = entry["df"]
        st.caption(f"Rows: **{len(df_cur):,}** · Columns: **{df_cur.shape[1]}**")
    else:
        st.warning("No dataset loaded yet.")

    st.divider()
    theme_choice = st.toggle("Light Mode", value=(st.session_state["theme_mode"] == "light"))
    st.session_state["theme_mode"] = "light" if theme_choice else "dark"

    pinned_count = len(st.session_state["pinned_charts"])
    if pinned_count:
        st.info(f"📌 {pinned_count} chart(s) pinned for Report")

inject_custom_css(st.session_state["theme_mode"])
THEME = st.session_state["theme_mode"]


# ---------------------------------------------------------------------------
# Guard helper for pages needing an active dataset
# ---------------------------------------------------------------------------
def require_dataset() -> Optional[Dict[str, Any]]:
    entry = get_active_entry()
    if entry is None:
        st.warning("Please upload or select a dataset in the **Data Import Center** first.")
        return None
    if entry["df"].empty:
        st.warning("The active dataset currently has 0 rows. Adjust cleaning filters or load another dataset.")
        return entry
    return entry


# ---------------------------------------------------------------------------
# PAGE 1: DATA IMPORT CENTER
# ---------------------------------------------------------------------------
def page_data_import() -> None:
    render_header(
        "Module 01 · Ingestion & Hygiene",
        "Data Import Center",
        "Upload CSV or Excel datasets (including Web-Scraped outputs), inspect schema health, and prepare clean data for analysis.",
    )

    col_up, col_lib = st.columns([1.25, 1])

    with col_up:
        st.markdown("<div class='section-title'>Upload CSV or Excel Dataset</div>", unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Drag and drop CSV, TSV, or Excel (.xlsx/.xls) files",
            type=["csv", "xlsx", "xls", "tsv"],
            accept_multiple_files=True,
        )
        smart_clean = st.checkbox(
            "Smart Web-Scraping Parser (auto-convert currency '$1,299', ratings '4.5/5', percentages '45%', and dates)",
            value=True,
        )

        if uploaded_files:
            for up in uploaded_files:
                raw_bytes = up.getvalue()
                file_hash = hashlib.md5(raw_bytes).hexdigest()[:8]
                ext = Path(up.name).suffix.lower()
                sheet_name = None
                if ext in {".xlsx", ".xls"}:
                    try:
                        sheets = get_excel_sheet_names(raw_bytes)
                        if len(sheets) > 1:
                            sheet_name = st.selectbox(
                                f"Select Excel sheet for {up.name}",
                                sheets,
                                key=f"sheet_{up.name}_{file_hash}",
                            )
                        else:
                            sheet_name = sheets[0]
                    except Exception as exc:
                        st.error(f"Could not read Excel workbook '{up.name}': {exc}")
                        continue

                if up.name not in st.session_state["datasets"] or st.button(f"Reload '{up.name}'", key=f"reload_{up.name}_{file_hash}"):
                    try:
                        df, meta = load_dataset_from_bytes(
                            raw_bytes=raw_bytes,
                            filename=up.name,
                            source_type="uploaded",
                            sheet_name=sheet_name,
                            smart_clean=smart_clean,
                            persist_temp=True,
                        )
                        _register_dataset(df, meta)
                        st.success(f"Loaded **{up.name}** ({meta.rows:,} rows × {meta.columns} columns).")
                    except Exception as exc:
                        st.error(f"Failed to load '{up.name}': {exc}")

    with col_lib:
        st.markdown("<div class='section-title'>Sample & Local Workspace Datasets</div>", unsafe_allow_html=True)
        local_datasets = discover_local_datasets()
        if local_datasets:
            selected_local = st.selectbox(
                "Choose a built-in or workspace dataset (includes Web-Scraped dataset)",
                list(local_datasets.keys()),
            )
            info = local_datasets[selected_local]
            st.caption(f"Location: `{info['path'].name}` · Size: **{info['size_str']}**")
            if st.button("Load Selected Dataset", type="primary", width="stretch"):
                try:
                    df, meta = load_dataset_from_path(
                        info["path"],
                        source_type=info["source_type"],
                        smart_clean=smart_clean,
                    )
                    _register_dataset(df, meta)
                    st.success(f"Activated **{meta.name}**!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error loading dataset: {exc}")
        else:
            st.info("No local datasets found in `data/` or `temp_uploads/`.")

    entry = get_active_entry()
    if entry is None:
        return

    df: pd.DataFrame = entry["df"]
    meta: DatasetMetadata = entry["meta"]

    st.divider()
    st.markdown(f"<div class='section-title'>Active Dataset Overview — {meta.name}</div>", unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Rows", f"{len(df):,}", f"Raw: {len(entry['raw_df']):,}")
    with c2:
        render_kpi_card("Columns", f"{df.shape[1]:,}", f"Format: {meta.file_format}")
    with c3:
        miss_cells = int(df.isna().sum().sum())
        tot_cells = max(df.shape[0] * df.shape[1], 1)
        render_kpi_card("Missing Cells", f"{miss_cells:,}", f"{(miss_cells / tot_cells) * 100:.2f}% of dataset")
    with c4:
        dup_cnt = int(df.duplicated().sum()) if not df.empty else 0
        render_kpi_card("Duplicate Rows", f"{dup_cnt:,}", "Exact row matches")
    with c5:
        mem_mb = df.memory_usage(deep=True).sum() / (1024**2)
        render_kpi_card("Memory Size", f"{mem_mb:.2f} MB", f"Loaded {meta.loaded_at.split()[1]}")

    if meta.cleaning_notes:
        with st.expander("Smart Ingestion & Parsing Log", expanded=False):
            for note in meta.cleaning_notes:
                st.write(f"• {note}")

    # Hygiene controls
    st.markdown("<div class='section-title'>Data Quality & Cleaning Controls</div>", unsafe_allow_html=True)
    hc1, hc2, hc3 = st.columns([1.2, 1.8, 1])
    with hc1:
        drop_dups = st.checkbox("Remove duplicate rows", value=False)
    with hc2:
        miss_strategy = st.selectbox(
            "Missing value handling",
            [
                "Keep as-is",
                "Drop rows with any missing",
                "Fill numeric with median & categorical with mode",
                "Fill numeric with mean & categorical with Unknown",
            ],
        )
    with hc3:
        st.write("")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Apply Cleaning", type="primary", width="stretch"):
                cleaned_df, summary_msg = handle_missing_and_duplicates(
                    entry["raw_df"], drop_duplicates=drop_dups, missing_strategy=miss_strategy
                )
                entry["df"] = cleaned_df
                st.success(summary_msg)
                st.rerun()
        with b2:
            if st.button("Reset Raw", width="stretch"):
                entry["df"] = entry["raw_df"].copy()
                st.info("Restored original loaded dataset.")
                st.rerun()

    st.markdown("<div class='section-title'>Raw Dataset Preview</div>", unsafe_allow_html=True)
    preview_rows = st.slider("Rows to preview", min_value=10, max_value=min(500, max(10, len(df))), value=min(50, max(10, len(df))))
    st.dataframe(df.head(preview_rows), width="stretch", height=360)


# ---------------------------------------------------------------------------
# PAGE 2: DATA EXPLORATION WORKSPACE
# ---------------------------------------------------------------------------
def page_data_exploration() -> None:
    render_header(
        "Module 02 · Profiling & Diagnostics",
        "Data Exploration Workspace",
        "Inspect column types, descriptive statistics (mean, median, mode, min, max), missing-value patterns, and correlations.",
    )
    entry = require_dataset()
    if entry is None or entry["df"].empty:
        return
    df: pd.DataFrame = entry["df"]

    cols_info = classify_columns(df)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Numerical Columns", str(len(cols_info["numerical"])), ", ".join(cols_info["numerical"][:3]) or "None")
    with c2:
        render_kpi_card("Categorical Columns", str(len(cols_info["categorical"])), ", ".join(cols_info["categorical"][:3]) or "None")
    with c3:
        render_kpi_card("Datetime Columns", str(len(cols_info["datetime"])), ", ".join(cols_info["datetime"][:3]) or "None")
    with c4:
        render_kpi_card("Boolean Columns", str(len(cols_info["boolean"])), ", ".join(cols_info["boolean"][:3]) or "None")

    tab_schema, tab_stats, tab_missing, tab_corr, tab_patterns = st.tabs(
        [
            "Schema & Types",
            "Descriptive Statistics",
            "Missing Value Analysis",
            "Correlation Analysis",
            "Detected Patterns",
        ]
    )

    with tab_schema:
        st.dataframe(get_column_schema(df), width="stretch", hide_index=True)

    with tab_stats:
        st.markdown("<div class='section-title'>Numerical Variables (Mean, Median, Mode, Min, Max & Outliers)</div>", unsafe_allow_html=True)
        num_df = compute_numerical_summary(df)
        if not num_df.empty:
            st.dataframe(num_df, width="stretch", hide_index=True)
        else:
            st.info("No numerical columns found in this dataset.")

        st.markdown("<div class='section-title'>Categorical Variables Summary</div>", unsafe_allow_html=True)
        cat_df = compute_categorical_summary(df)
        if not cat_df.empty:
            st.dataframe(cat_df, width="stretch", hide_index=True)
        else:
            st.info("No categorical columns found in this dataset.")

    with tab_missing:
        miss_df = compute_missing_distribution(df)
        col_m1, col_m2 = st.columns([1.1, 1])
        with col_m1:
            st.dataframe(miss_df, width="stretch", hide_index=True)
        with col_m2:
            miss_nonzero = miss_df[miss_df["Missing Count"] > 0]
            if not miss_nonzero.empty:
                fig = px.bar(
                    miss_nonzero,
                    x="Missing (%)",
                    y="Column",
                    orientation="h",
                    color="Missing (%)",
                    color_continuous_scale=["#38BDF8", "#6366F1", "#EC4899"],
                    title="Missing Value Distribution (%)",
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#0F172A" if THEME == "dark" else "#FFFFFF",
                    font_color="#F1F5F9" if THEME == "dark" else "#0F172A",
                    coloraxis_showscale=False,
                )
                fig.update_yaxes(categoryorder="total ascending")
                st.plotly_chart(fig, width="stretch")
            else:
                st.success("Zero missing values detected across all columns.")

    with tab_corr:
        corr_method = st.radio("Correlation Method", ["pearson", "spearman", "kendall"], horizontal=True)
        corr_matrix, pairs_df = compute_correlation_analysis(df, method=corr_method)
        if corr_matrix.empty:
            st.info("At least 2 numerical columns with variance are required for correlation analysis.")
        else:
            c_left, c_right = st.columns([1.25, 1])
            with c_left:
                fig = px.imshow(
                    corr_matrix.round(2),
                    text_auto=True,
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title=f"{corr_method.capitalize()} Correlation Matrix",
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#F1F5F9" if THEME == "dark" else "#0F172A",
                    height=440,
                )
                st.plotly_chart(fig, width="stretch")
            with c_right:
                st.markdown("**Strongest Variable Relationships**")
                st.dataframe(pairs_df, width="stretch", hide_index=True, height=400)

    with tab_patterns:
        patterns = detect_dataset_patterns(df)
        p_cols = st.columns(2)
        for idx, pat in enumerate(patterns):
            with p_cols[idx % 2]:
                st.markdown(
                    f"""
                    <div class="story-card">
                        <span class="pattern-pill">{pat['type']}</span>
                        <div class="story-headline">{pat['title']}</div>
                        <div class="story-body">{pat['detail']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# PAGE 3: VISUALIZATION STUDIO
# ---------------------------------------------------------------------------
def page_visualization_studio() -> None:
    render_header(
        "Module 03 · Chart Builder",
        "Visualization Studio",
        "Craft interactive Plotly and publication-grade Matplotlib/Seaborn charts with full customization and PNG/HTML export.",
    )
    entry = require_dataset()
    if entry is None or entry["df"].empty:
        return
    df: pd.DataFrame = entry["df"]
    cols_info = classify_columns(df)
    all_cols = list(df.columns)
    num_cols = cols_info["numerical"]
    cat_cols = cols_info["categorical"] + cols_info["boolean"]

    ctrl_col, canvas_col = st.columns([1, 2.2])

    with ctrl_col:
        st.markdown("<div class='section-title'>Chart Configuration</div>", unsafe_allow_html=True)
        chart_type = st.selectbox("Chart Type", CHART_TYPES)
        render_engine = st.radio(
            "Rendering Engine",
            ["Plotly (Interactive)", "Matplotlib / Seaborn (Static)"],
            horizontal=False,
        )

        # Intelligent defaults per chart type
        default_x = cat_cols[0] if (cat_cols and chart_type in {"Bar Chart", "Pie Chart", "Donut Chart", "Box Plot"}) else (
            cols_info["datetime"][0] if (cols_info["datetime"] and chart_type in {"Line Chart", "Area Chart"}) else all_cols[0]
        )
        default_y = num_cols[0] if num_cols else (all_cols[1] if len(all_cols) > 1 else all_cols[0])
        if chart_type == "Scatter Plot" and len(num_cols) >= 2:
            default_x, default_y = num_cols[0], num_cols[1]

        needs_xy = chart_type != "Correlation Matrix"
        needs_y = chart_type not in {"Correlation Matrix", "Histogram"}

        x_col = None
        y_col = None
        if needs_xy:
            x_idx = all_cols.index(default_x) if default_x in all_cols else 0
            x_col = st.selectbox("X-Axis Column", all_cols, index=x_idx)

        if needs_y:
            y_options = ["(Record Count)"] + all_cols if chart_type in {"Bar Chart", "Pie Chart", "Donut Chart", "Line Chart", "Area Chart"} else all_cols
            y_default_idx = y_options.index(default_y) if default_y in y_options else 0
            y_sel = st.selectbox("Y-Axis Column", y_options, index=y_default_idx)
            y_col = None if y_sel == "(Record Count)" else y_sel

        color_options = ["None"] + [c for c in all_cols if c != x_col]
        color_col = st.selectbox("Group / Color By", color_options)

        aggregation = "Mean"
        if chart_type in {"Bar Chart", "Line Chart", "Area Chart", "Pie Chart", "Donut Chart"}:
            default_agg_idx = AGGREGATIONS.index("Sum") if chart_type in {"Pie Chart", "Donut Chart", "Area Chart"} else 0
            aggregation = st.selectbox("Aggregation Method", AGGREGATIONS, index=default_agg_idx)

        with st.expander("Labels, Legend & Styling", expanded=False):
            custom_title = st.text_input("Chart Title", placeholder="Auto-generated if blank")
            x_label = st.text_input("Custom X-Axis Label", placeholder="Column name")
            y_label = st.text_input("Custom Y-Axis Label", placeholder="Column name")
            palette_name = st.selectbox("Color Palette", list(PALETTES.keys()))
            show_legend = st.checkbox("Show Legend", value=True)
            show_values = st.checkbox("Show Data Labels (Bar)", value=False)
            top_n = st.slider("Max Categories (Top-N)", 5, 30, 15)
            bins = st.slider("Histogram Bins", 5, 60, 25) if chart_type == "Histogram" else 25

    spec = ChartSpec(
        chart_type=chart_type,
        x_col=x_col,
        y_col=y_col,
        color_col=None if color_col == "None" else color_col,
        aggregation=aggregation,
        title=custom_title,
        x_label=x_label,
        y_label=y_label,
        show_legend=show_legend,
        palette_name=palette_name,
        theme=THEME,
        top_n=top_n,
        bins=bins,
        show_values=show_values,
    )

    with canvas_col:
        try:
            plotly_fig = build_plotly_chart(df, spec)
            mpl_fig, png_bytes = build_matplotlib_chart(df, spec, dpi=180)
            plt.close(mpl_fig)

            if render_engine.startswith("Plotly"):
                st.plotly_chart(plotly_fig, width="stretch")
            else:
                st.image(png_bytes, width="stretch")

            # Export & Pin Toolbar
            st.markdown("<div class='section-title'>Export & Report Actions</div>", unsafe_allow_html=True)
            ex1, ex2, ex3 = st.columns(3)
            safe_slug = chart_type.lower().replace(" ", "_")
            with ex1:
                st.download_button(
                    "⬇️ Download PNG",
                    data=png_bytes,
                    file_name=f"vizstory_{safe_slug}.png",
                    mime="image/png",
                    width="stretch",
                )
            with ex2:
                html_bytes = plotly_fig.to_html(include_plotlyjs="cdn").encode("utf-8")
                st.download_button(
                    "🌐 Download Interactive HTML",
                    data=html_bytes,
                    file_name=f"vizstory_{safe_slug}.html",
                    mime="text/html",
                    width="stretch",
                )
            with ex3:
                chart_label = custom_title.strip() or f"{chart_type}: {x_col or 'Matrix'}" + (f" vs {y_col}" if y_col else "")
                if st.button("📌 Pin Chart to Report", type="primary", width="stretch"):
                    st.session_state["pinned_charts"].append(
                        {
                            "title": chart_label,
                            "png_bytes": png_bytes,
                            "caption": f"{chart_type} ({aggregation}) generated in VizStory Visualization Studio.",
                        }
                    )
                    st.success(f"Pinned '{chart_label}'! Total pinned: {len(st.session_state['pinned_charts'])}")

        except Exception as exc:
            st.error(f"Unable to render {chart_type} with the current column selection: {exc}")


# ---------------------------------------------------------------------------
# PAGE 4: INTERACTIVE ANALYTICS DASHBOARD
# ---------------------------------------------------------------------------
def page_analytics_dashboard() -> None:
    render_header(
        "Module 04 · Executive Cockpit",
        "Interactive Analytics Dashboard",
        "Dynamic multi-view analytics workspace. Filter by timeframe, categories, and metric bounds to update every visual live.",
    )
    entry = require_dataset()
    if entry is None or entry["df"].empty:
        return
    df: pd.DataFrame = entry["df"]

    cols_info = classify_columns(df)
    defaults = pick_default_columns(df)

    # Interactive Filter Bar
    with st.expander("🎛️ Dashboard Filters & Metric Controls", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        num_cols = cols_info["numerical"]
        cat_cols = cols_info["categorical"] + cols_info["boolean"]
        date_cols = cols_info["datetime"]

        with f1:
            metric_col = (
                st.selectbox(
                    "Primary Metric (KPI)",
                    num_cols,
                    index=num_cols.index(defaults["metric"]) if defaults["metric"] in num_cols else 0,
                )
                if num_cols
                else None
            )
            secondary_options = [c for c in num_cols if c != metric_col]
            secondary_metric = st.selectbox("Comparison Metric", secondary_options) if secondary_options else None

        with f2:
            category_col = (
                st.selectbox(
                    "Primary Category",
                    cat_cols,
                    index=cat_cols.index(defaults["category"]) if defaults["category"] in cat_cols else 0,
                )
                if cat_cols
                else None
            )
            agg_mode = st.radio("Aggregation", ["Sum", "Mean"], horizontal=True)

        with f3:
            date_col = None
            date_range = None
            if date_cols:
                date_col = st.selectbox("Date Column", date_cols)
                valid_dates = df[date_col].dropna()
                if not valid_dates.empty:
                    min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
                    if min_d < max_d:
                        picked_dates = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
                        if isinstance(picked_dates, tuple) and len(picked_dates) == 2:
                            date_range = (pd.Timestamp(picked_dates[0]), pd.Timestamp(picked_dates[1]))
            else:
                st.caption("No datetime column detected — sequential trend mode active.")

        with f4:
            cat_filters: Dict[str, List[Any]] = {}
            if category_col:
                unique_vals = sorted(df[category_col].dropna().astype(str).unique().tolist())
                if len(unique_vals) <= 60:
                    selected_cats = st.multiselect(
                        f"Filter {category_col}",
                        unique_vals,
                        default=unique_vals,
                    )
                    if selected_cats and len(selected_cats) < len(unique_vals):
                        cat_filters[category_col] = selected_cats

            numeric_range = None
            if metric_col:
                s_num = pd.to_numeric(df[metric_col], errors="coerce").dropna()
                if not s_num.empty and float(s_num.min()) < float(s_num.max()):
                    lo, hi = float(s_num.min()), float(s_num.max())
                    numeric_range = st.slider(
                        f"{metric_col} Range",
                        min_value=lo,
                        max_value=hi,
                        value=(lo, hi),
                    )

    filtered_df = apply_dashboard_filters(
        df=df,
        date_col=date_col,
        date_range=date_range,
        category_filters=cat_filters,
        numeric_col=metric_col,
        numeric_range=numeric_range,
    )

    if filtered_df.empty:
        st.warning("No records match the current filter combination. Broaden your filter selection.")
        return

    kpis = compute_dashboard_kpis(filtered_df, df, metric_col, category_col)

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Active Records", f"{kpis['active_rows']:,}", f"{kpis['row_share']:.1f}% of {kpis['total_rows']:,}")
    with k2:
        if metric_col:
            render_kpi_card(f"Total {metric_col}", _fmt_kpi(kpis["metric_total"]), f"Peak: {_fmt_kpi(kpis['metric_max'])}")
        else:
            render_kpi_card("Columns", str(filtered_df.shape[1]), "Active attributes")
    with k3:
        if metric_col:
            render_kpi_card(f"Mean {metric_col}", _fmt_kpi(kpis["metric_mean"]), f"Median: {_fmt_kpi(kpis['metric_median'])}")
        else:
            render_kpi_card("Unique Categories", str(kpis["unique_cats"]), category_col or "—")
    with k4:
        render_kpi_card(
            f"Top {category_col or 'Segment'}",
            kpis["top_cat"][:18] + ("…" if len(kpis["top_cat"]) > 18 else ""),
            f"{kpis['top_cat_share']:.1f}% share ({kpis['unique_cats']} groups)",
        )
    with k5:
        render_kpi_card("Data Completeness", f"{kpis['completeness']:.1f}%", "Non-null cell ratio")

    st.write("")
    # 2x2 Dynamic Visual Grid
    row1_l, row1_r = st.columns(2)
    with row1_l:
        fig_trend = build_trend_figure(filtered_df, date_col, metric_col, category_col, agg_mode=agg_mode, theme=THEME)
        if fig_trend is not None:
            st.plotly_chart(fig_trend, width="stretch")
        else:
            st.info("Trend chart requires at least one numerical column.")
    with row1_r:
        fig_cat = build_category_comparison_figure(filtered_df, category_col, metric_col, agg_mode=agg_mode, theme=THEME)
        if fig_cat is not None:
            st.plotly_chart(fig_cat, width="stretch")
        else:
            st.info("Category comparison requires a categorical column.")

    row2_l, row2_r = st.columns(2)
    with row2_l:
        fig_dist = build_distribution_figure(filtered_df, metric_col, category_col, theme=THEME)
        if fig_dist is not None:
            st.plotly_chart(fig_dist, width="stretch")
        else:
            st.info("Distribution chart requires a numerical column.")
    with row2_r:
        fig_rel = build_relationship_figure(filtered_df, metric_col, secondary_metric, category_col, theme=THEME)
        if fig_rel is not None:
            st.plotly_chart(fig_rel, width="stretch")
        else:
            st.info("Relationship analysis requires at least two numerical columns.")


# ---------------------------------------------------------------------------
# PAGE 5: DATA STORYTELLING MODULE
# ---------------------------------------------------------------------------
def page_data_storytelling() -> None:
    render_header(
        "Module 05 · Automated Narrative",
        "Data Storytelling Studio",
        "Translate statistical patterns, correlations, trends, and outliers into clear, factual business narratives.",
    )
    entry = require_dataset()
    if entry is None or entry["df"].empty:
        return
    df: pd.DataFrame = entry["df"]

    cols_info = classify_columns(df)
    num_cols = cols_info["numerical"]
    cat_cols = cols_info["categorical"]
    date_cols = cols_info["datetime"]

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        focus_metric = st.selectbox("Focus Numerical Metric", num_cols) if num_cols else None
    with sc2:
        focus_cat = st.selectbox("Focus Category Dimension", cat_cols) if cat_cols else None
    with sc3:
        focus_date = st.selectbox("Focus Date Dimension", date_cols) if date_cols else None

    exec_summary, chapters = generate_data_story(
        df=df,
        focus_metric=focus_metric,
        focus_category=focus_cat,
        focus_date=focus_date,
        theme=THEME,
    )

    st.markdown("<div class='section-title'>Executive Story Summary</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='story-card'><div class='story-body'>{exec_summary.replace(chr(10), '<br/>')}</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='section-title'>Visual Storytelling Chapters</div>", unsafe_allow_html=True)
    for idx, ch in enumerate(chapters, start=1):
        col_text, col_chart = st.columns([1.05, 1.35])
        with col_text:
            st.markdown(
                f"""
                <div class="story-card">
                    <div class="story-q">Chapter {idx} · {ch.question}</div>
                    <div class="story-headline">{ch.headline}</div>
                    <div class="story-body">{ch.narrative}</div>
                    <div style="margin-top:12px;">
                        <span class="pattern-pill">{ch.key_metric_label}: {ch.key_metric_value}</span>
                        <span style="font-size:0.78rem;color:#94A3B8;margin-left:8px;">{ch.confidence_note}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_chart:
            if ch.chart_spec is not None:
                try:
                    fig = build_plotly_chart(df, ch.chart_spec)
                    fig.update_layout(height=330)
                    st.plotly_chart(fig, width="stretch")
                except Exception as exc:
                    st.info(f"Chart skipped: {exc}")
        st.divider()


# ---------------------------------------------------------------------------
# PAGE 6: COMPARISON & INSIGHTS
# ---------------------------------------------------------------------------
def page_comparison_insights() -> None:
    render_header(
        "Module 06 · Benchmarking & Extremes",
        "Comparison & Insights",
        "Benchmark categories head-to-head, compare numerical distributions, and surface highest and lowest performing records.",
    )
    entry = require_dataset()
    if entry is None or entry["df"].empty:
        return
    df: pd.DataFrame = entry["df"]

    cols_info = classify_columns(df)
    num_cols = cols_info["numerical"]
    cat_cols = cols_info["categorical"] + cols_info["boolean"]

    tab_cat, tab_num, tab_extremes = st.tabs(
        ["Category Benchmarking", "Numerical Variable Comparison", "Highest & Lowest Records"]
    )

    with tab_cat:
        if not cat_cols or not num_cols:
            st.info("Category benchmarking requires at least 1 categorical column and 1 numerical column.")
        else:
            cc1, cc2 = st.columns(2)
            with cc1:
                cmp_cat = st.selectbox("Select Category Column", cat_cols, key="cmp_cat")
            with cc2:
                cmp_metric = st.selectbox("Select Metric Column", num_cols, key="cmp_metric")

            comp_table = build_category_comparison_table(df, cmp_cat, cmp_metric)
            if comp_table.empty:
                st.warning("No valid pairs found for the selected columns.")
            else:
                top_row = comp_table.iloc[0]
                bot_row = comp_table.iloc[-1]
                k1, k2, k3 = st.columns(3)
                with k1:
                    render_kpi_card("Top Performing Category", str(top_row["Category"]), f"Total: {_fmt_kpi(top_row[f'Total {cmp_metric}'])} ({top_row['Share (%)']:.1f}%)")
                with k2:
                    render_kpi_card("Lowest Performing Category", str(bot_row["Category"]), f"Total: {_fmt_kpi(bot_row[f'Total {cmp_metric}'])} ({bot_row['Share (%)']:.1f}%)")
                with k3:
                    spread = float(top_row[f"Avg {cmp_metric}"] - bot_row[f"Avg {cmp_metric}"])
                    render_kpi_card("Average Gap (Top vs Bottom)", _fmt_kpi(spread), f"Across {len(comp_table)} categories")

                st.write("")
                g1, g2 = st.columns(2)
                with g1:
                    spec_bar = ChartSpec(chart_type="Bar Chart", x_col=cmp_cat, y_col=cmp_metric, aggregation="Mean", title=f"Average {cmp_metric} by {cmp_cat}", theme=THEME)
                    st.plotly_chart(build_plotly_chart(df, spec_bar), width="stretch")
                with g2:
                    spec_donut = ChartSpec(chart_type="Donut Chart", x_col=cmp_cat, y_col=cmp_metric, aggregation="Sum", title=f"Share of Total {cmp_metric}", theme=THEME)
                    st.plotly_chart(build_plotly_chart(df, spec_donut), width="stretch")

                st.dataframe(comp_table, width="stretch", hide_index=True)

    with tab_num:
        if not num_cols:
            st.info("No numerical columns available.")
        else:
            selected_nums = st.multiselect("Select Numerical Variables to Compare", num_cols, default=num_cols[: min(4, len(num_cols))])
            if selected_nums:
                num_cmp = build_numerical_comparison_table(df, selected_nums)
                st.dataframe(num_cmp, width="stretch", hide_index=True)

                # Normalized box comparison so variables with different scales can be compared visually
                norm_df = pd.DataFrame()
                for c in selected_nums:
                    s = pd.to_numeric(df[c], errors="coerce")
                    rng = s.max() - s.min()
                    norm_df[c] = (s - s.min()) / rng if rng and rng > 0 else 0.0
                melted = norm_df.melt(var_name="Variable", value_name="Normalized Score (0-1)")
                fig_norm = px.box(
                    melted.dropna(),
                    x="Variable",
                    y="Normalized Score (0-1)",
                    color="Variable",
                    color_discrete_sequence=PALETTES["VizStory Indigo & Violet"],
                    title="Normalized Scale Comparison (Min-Max Scaled 0 to 1)",
                )
                fig_norm.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#0F172A" if THEME == "dark" else "#FFFFFF",
                    font_color="#F1F5F9" if THEME == "dark" else "#0F172A",
                    showlegend=False,
                )
                st.plotly_chart(fig_norm, width="stretch")

    with tab_extremes:
        if not num_cols:
            st.info("No numerical columns available for extreme-value ranking.")
        else:
            ex_col1, ex_col2 = st.columns([1.2, 1])
            with ex_col1:
                rank_col = st.selectbox("Rank Records By", num_cols, key="rank_col")
            with ex_col2:
                top_k = st.slider("Number of Top / Bottom Records", 3, 25, 5)

            valid_ranked = df.dropna(subset=[rank_col])
            r_top, r_bot = st.columns(2)
            with r_top:
                st.markdown(f"**Top {top_k} Highest '{rank_col}' Records**")
                st.dataframe(valid_ranked.nlargest(top_k, rank_col), width="stretch", hide_index=True)
            with r_bot:
                st.markdown(f"**Bottom {top_k} Lowest '{rank_col}' Records**")
                st.dataframe(valid_ranked.nsmallest(top_k, rank_col), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: REPORT GENERATOR
# ---------------------------------------------------------------------------
def page_report_generator() -> None:
    render_header(
        "Module 07 · Executive Deliverables",
        "Report Generator",
        "Compile dataset diagnostics, statistical findings, storytelling insights, and charts into downloadable PDF & HTML reports.",
    )
    entry = require_dataset()
    if entry is None or entry["df"].empty:
        return
    df: pd.DataFrame = entry["df"]
    meta: DatasetMetadata = entry["meta"]

    rc1, rc2 = st.columns(2)
    with rc1:
        report_title = st.text_input("Report Title", value=f"VizStory Analysis — {meta.name}")
    with rc2:
        author_name = st.text_input("Prepared By", value="VizStory Analytics Team")

    include_story_charts = st.checkbox("Auto-include Storytelling Charts in Report", value=True)

    # Pinned Studio Charts management
    pinned = st.session_state["pinned_charts"]
    st.markdown("<div class='section-title'>Included Charts</div>", unsafe_allow_html=True)
    if pinned:
        st.success(f"{len(pinned)} custom chart(s) pinned from Visualization Studio.")
        if st.button("Clear Pinned Charts"):
            st.session_state["pinned_charts"] = []
            st.rerun()
    else:
        st.info("No custom charts pinned from Visualization Studio yet. You can pin charts in Module 03 or rely on auto-included Storytelling charts.")

    exec_summary, chapters = generate_data_story(df=df, theme="dark")

    report_charts: List[Dict[str, Any]] = list(pinned)
    if include_story_charts:
        for ch in chapters:
            if ch.chart_spec is not None:
                try:
                    fig, png_bytes = build_matplotlib_chart(df, ch.chart_spec, dpi=150)
                    plt.close(fig)
                    report_charts.append(
                        {
                            "title": ch.headline,
                            "png_bytes": png_bytes,
                            "caption": f"{ch.question} — {ch.key_metric_label}: {ch.key_metric_value}",
                        }
                    )
                except Exception:
                    continue

    html_bytes = generate_html_report(
        df=df,
        metadata=meta,
        exec_summary=exec_summary,
        chapters=chapters,
        charts=report_charts,
        report_title=report_title,
        author_name=author_name,
    )
    pdf_bytes = generate_pdf_report(
        df=df,
        metadata=meta,
        exec_summary=exec_summary,
        chapters=chapters,
        charts=report_charts,
        report_title=report_title,
        author_name=author_name,
    )

    dl1, dl2 = st.columns(2)
    slug = Path(meta.name).stem
    with dl1:
        st.download_button(
            "📥 Download Full PDF Report",
            data=pdf_bytes,
            file_name=f"vizstory_report_{slug}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "🌐 Download Interactive HTML Report",
            data=html_bytes,
            file_name=f"vizstory_report_{slug}.html",
            mime="text/html",
            width="stretch",
        )

    st.markdown("<div class='section-title'>Report Preview Summary</div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        - **Dataset:** `{meta.name}` ({len(df):,} rows × {df.shape[1]} columns)
        - **Storytelling Chapters Included:** {len(chapters)}
        - **Visual Charts Embedded:** {len(report_charts)} high-DPI PNG charts
        - **PDF Size:** {len(pdf_bytes) / 1024:.1f} KB · **HTML Size:** {len(html_bytes) / 1024:.1f} KB
        """
    )

    if report_charts:
        with st.expander(f"Preview Embedded Charts ({len(report_charts)}) & Individual PNG Downloads", expanded=False):
            cols = st.columns(2)
            for idx, item in enumerate(report_charts):
                with cols[idx % 2]:
                    st.image(item["png_bytes"], caption=item["title"], width="stretch")
                    st.download_button(
                        f"Download PNG #{idx + 1}",
                        data=item["png_bytes"],
                        file_name=f"vizstory_chart_{idx + 1}.png",
                        mime="image/png",
                        key=f"rep_png_{idx}",
                    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
PAGE_ROUTER = {
    "Data Import Center": page_data_import,
    "Data Exploration": page_data_exploration,
    "Visualization Studio": page_visualization_studio,
    "Analytics Dashboard": page_analytics_dashboard,
    "Data Storytelling": page_data_storytelling,
    "Comparison & Insights": page_comparison_insights,
    "Report Generator": page_report_generator,
}

PAGE_ROUTER.get(st.session_state["nav_page"], page_data_import)()
