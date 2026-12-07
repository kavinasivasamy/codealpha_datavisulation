"""
dashboard.py
Interactive Analytics Dashboard Engine for VizStory.

Applies dynamic sidebar/inline filters (date ranges, categories, numeric bounds),
computes real-time KPIs, and generates coordinated Plotly dashboard visuals:
trend analysis, category comparisons, distributions, and variable relationships.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_explorer import classify_columns, compute_correlation_analysis
from visualization_engine import PALETTES, get_theme_tokens


def pick_default_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Heuristically choose meaningful default date, category, and metric columns."""
    cols_info = classify_columns(df)
    num_cols = cols_info["numerical"]
    cat_cols = [
        c for c in cols_info["categorical"]
        if 1 < df[c].nunique(dropna=True) <= max(40, int(len(df) * 0.4))
    ] or cols_info["categorical"]
    date_cols = cols_info["datetime"]

    # Prefer non-ID numeric columns with highest variance/name relevance
    priority_num = [
        c for c in num_cols
        if not any(k in c.lower() for k in ["id", "zip", "code", "index"])
    ]
    primary_num = priority_num[0] if priority_num else (num_cols[0] if num_cols else None)
    secondary_num = (
        priority_num[1]
        if len(priority_num) > 1
        else (num_cols[1] if len(num_cols) > 1 else None)
    )

    primary_cat = cat_cols[0] if cat_cols else None
    secondary_cat = cat_cols[1] if len(cat_cols) > 1 else None
    primary_date = date_cols[0] if date_cols else None

    return {
        "date": primary_date,
        "category": primary_cat,
        "secondary_category": secondary_cat,
        "metric": primary_num,
        "secondary_metric": secondary_num,
    }


def apply_dashboard_filters(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    date_range: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None,
    category_filters: Optional[Dict[str, List[Any]]] = None,
    numeric_col: Optional[str] = None,
    numeric_range: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """Filter DataFrame dynamically according to active dashboard controls."""
    if df is None or df.empty:
        return df

    filtered = df.copy()

    if date_col and date_col in filtered.columns and date_range and len(date_range) == 2:
        start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        # Include full end day
        end_dt = end_dt + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        mask = filtered[date_col].between(start_dt, end_dt)
        filtered = filtered[mask]

    if category_filters:
        for col, selected_vals in category_filters.items():
            if col in filtered.columns and selected_vals:
                filtered = filtered[filtered[col].astype(str).isin([str(v) for v in selected_vals])]

    if numeric_col and numeric_col in filtered.columns and numeric_range and len(numeric_range) == 2:
        low, high = numeric_range
        num_series = pd.to_numeric(filtered[numeric_col], errors="coerce")
        filtered = filtered[num_series.between(low, high)]

    return filtered.reset_index(drop=True)


def compute_dashboard_kpis(
    filtered_df: pd.DataFrame,
    original_df: pd.DataFrame,
    metric_col: Optional[str],
    category_col: Optional[str],
) -> Dict[str, Any]:
    """Compute live KPI card figures strictly from filtered dataset values."""
    total_rows = len(original_df) if original_df is not None else 0
    active_rows = len(filtered_df) if filtered_df is not None else 0
    row_share = round((active_rows / total_rows) * 100, 1) if total_rows else 0.0

    completeness = 0.0
    if filtered_df is not None and not filtered_df.empty:
        total_cells = filtered_df.shape[0] * filtered_df.shape[1]
        non_null = int(filtered_df.notna().sum().sum())
        completeness = round((non_null / total_cells) * 100, 1) if total_cells else 0.0

    metric_total = None
    metric_mean = None
    metric_median = None
    metric_max = None
    if metric_col and filtered_df is not None and not filtered_df.empty and metric_col in filtered_df.columns:
        s = pd.to_numeric(filtered_df[metric_col], errors="coerce").dropna()
        if not s.empty:
            metric_total = float(s.sum())
            metric_mean = float(s.mean())
            metric_median = float(s.median())
            metric_max = float(s.max())

    top_cat = "—"
    top_cat_share = 0.0
    unique_cats = 0
    if category_col and filtered_df is not None and not filtered_df.empty and category_col in filtered_df.columns:
        cat_s = filtered_df[category_col].dropna().astype(str)
        unique_cats = int(cat_s.nunique())
        if not cat_s.empty:
            if metric_col and metric_col in filtered_df.columns:
                grp = filtered_df.groupby(category_col, dropna=True)[metric_col].sum(numeric_only=True).sort_values(ascending=False)
                if not grp.empty and grp.sum() != 0:
                    top_cat = str(grp.index[0])
                    top_cat_share = round((float(grp.iloc[0]) / float(grp.sum())) * 100, 1)
                else:
                    vc = cat_s.value_counts()
                    top_cat = str(vc.index[0])
                    top_cat_share = round((int(vc.iloc[0]) / len(cat_s)) * 100, 1)
            else:
                vc = cat_s.value_counts()
                top_cat = str(vc.index[0])
                top_cat_share = round((int(vc.iloc[0]) / len(cat_s)) * 100, 1)

    return {
        "active_rows": active_rows,
        "total_rows": total_rows,
        "row_share": row_share,
        "completeness": completeness,
        "metric_total": metric_total,
        "metric_mean": metric_mean,
        "metric_median": metric_median,
        "metric_max": metric_max,
        "top_cat": top_cat,
        "top_cat_share": top_cat_share,
        "unique_cats": unique_cats,
    }


def _apply_dash_layout(fig: go.Figure, title: str, theme: str, x_title: str = "", y_title: str = "") -> go.Figure:
    tokens = get_theme_tokens(theme)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=tokens["text"], family="Inter, Segoe UI, sans-serif"), x=0.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=tokens["bg"],
        font=dict(color=tokens["text"], family="Inter, Segoe UI, sans-serif", size=11.5),
        margin=dict(l=40, r=20, t=50, b=40),
        height=370,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=tokens["text"])),
    )
    fig.update_xaxes(title_text=x_title, gridcolor=tokens["grid"], tickfont=dict(color=tokens["muted"]))
    fig.update_yaxes(title_text=y_title, gridcolor=tokens["grid"], tickfont=dict(color=tokens["muted"]))
    return fig


def build_trend_figure(
    df: pd.DataFrame,
    date_col: Optional[str],
    metric_col: Optional[str],
    category_col: Optional[str],
    agg_mode: str = "Sum",
    theme: str = "dark",
) -> Optional[go.Figure]:
    """Build a time-series or sequential trend chart."""
    if df is None or df.empty or not metric_col:
        return None
    palette = PALETTES["VizStory Indigo & Violet"]

    if date_col and date_col in df.columns:
        work = df.dropna(subset=[date_col, metric_col]).sort_values(by=date_col).copy()
        if work.empty:
            return None
        # Resample if too many distinct timestamps
        if work[date_col].nunique() > 60:
            work["_period"] = work[date_col].dt.to_period("M").dt.to_timestamp()
            x_key = "_period"
        else:
            x_key = date_col

        func = "sum" if agg_mode == "Sum" else "mean"
        if category_col and category_col in work.columns and work[category_col].nunique() <= 6:
            agg_df = work.groupby([x_key, category_col])[metric_col].agg(func).reset_index()
            fig = px.line(agg_df, x=x_key, y=metric_col, color=category_col, markers=True, color_discrete_sequence=palette)
        else:
            agg_df = work.groupby(x_key)[metric_col].agg(func).reset_index()
            fig = px.area(agg_df, x=x_key, y=metric_col, color_discrete_sequence=palette)
        return _apply_dash_layout(fig, f"{metric_col} Trend Over Time ({agg_mode})", theme, date_col, metric_col)

    # Fallback if no datetime column: rolling average across record order
    s = pd.to_numeric(df[metric_col], errors="coerce").dropna().reset_index(drop=True)
    if s.empty:
        return None
    window = max(3, min(20, len(s) // 10)) if len(s) >= 15 else 1
    trend_df = pd.DataFrame({"Record Index": np.arange(1, len(s) + 1), metric_col: s.values})
    if window > 1:
        trend_df["Moving Avg"] = trend_df[metric_col].rolling(window=window, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend_df["Record Index"], y=trend_df[metric_col], mode="lines", name="Actual", line=dict(color="rgba(99,102,241,0.35)", width=1.5)))
        fig.add_trace(go.Scatter(x=trend_df["Record Index"], y=trend_df["Moving Avg"], mode="lines", name=f"{window}-pt Moving Avg", line=dict(color="#38BDF8", width=2.8)))
    else:
        fig = px.line(trend_df, x="Record Index", y=metric_col, markers=True, color_discrete_sequence=palette)
    return _apply_dash_layout(fig, f"{metric_col} Progression & Moving Average", theme, "Record Sequence", metric_col)


def build_category_comparison_figure(
    df: pd.DataFrame,
    category_col: Optional[str],
    metric_col: Optional[str],
    agg_mode: str = "Mean",
    theme: str = "dark",
) -> Optional[go.Figure]:
    """Build top categories comparison bar chart."""
    if df is None or df.empty or not category_col or category_col not in df.columns:
        return None
    palette = PALETTES["VizStory Indigo & Violet"]
    work = df.dropna(subset=[category_col]).copy()
    if work.empty:
        return None

    if metric_col and metric_col in work.columns:
        func = "sum" if agg_mode == "Sum" else "mean"
        grp = (
            work.groupby(category_col)[metric_col]
            .agg(func)
            .sort_values(ascending=False)
            .head(12)
            .reset_index()
        )
        fig = px.bar(
            grp,
            x=metric_col,
            y=category_col,
            orientation="h",
            color=metric_col,
            color_continuous_scale=["#3B82F6", "#6366F1", "#A855F7"],
            text_auto=".2s",
        )
        fig.update_yaxes(categoryorder="total ascending")
        fig.update_layout(coloraxis_showscale=False)
        return _apply_dash_layout(fig, f"Top {category_col} by {agg_mode} {metric_col}", theme, metric_col, category_col)

    vc = work[category_col].astype(str).value_counts().head(12).reset_index()
    vc.columns = [category_col, "Count"]
    fig = px.bar(vc, x="Count", y=category_col, orientation="h", color_discrete_sequence=palette, text_auto=True)
    fig.update_yaxes(categoryorder="total ascending")
    return _apply_dash_layout(fig, f"Top Categories in {category_col}", theme, "Count", category_col)


def build_distribution_figure(
    df: pd.DataFrame,
    metric_col: Optional[str],
    category_col: Optional[str],
    theme: str = "dark",
) -> Optional[go.Figure]:
    """Build distribution histogram with optional category overlay."""
    if df is None or df.empty or not metric_col or metric_col not in df.columns:
        return None
    palette = PALETTES["VizStory Indigo & Violet"]
    work = df.dropna(subset=[metric_col]).copy()
    if work.empty:
        return None

    color_arg = category_col if (category_col and category_col in work.columns and work[category_col].nunique() <= 6) else None
    fig = px.histogram(
        work,
        x=metric_col,
        color=color_arg,
        nbins=28,
        marginal="box",
        color_discrete_sequence=palette,
        opacity=0.85,
    )
    return _apply_dash_layout(fig, f"Distribution of {metric_col}", theme, metric_col, "Frequency")


def build_relationship_figure(
    df: pd.DataFrame,
    metric_x: Optional[str],
    metric_y: Optional[str],
    category_col: Optional[str],
    theme: str = "dark",
) -> Optional[go.Figure]:
    """Build scatter relationship chart (or correlation heatmap fallback)."""
    if df is None or df.empty:
        return None
    palette = PALETTES["VizStory Indigo & Violet"]
    num_cols = classify_columns(df)["numerical"]

    if metric_x and metric_y and metric_x != metric_y and metric_x in df.columns and metric_y in df.columns:
        work = df.dropna(subset=[metric_x, metric_y]).copy()
        if work.empty:
            return None
        color_arg = category_col if (category_col and category_col in work.columns and work[category_col].nunique() <= 8) else None
        fig = px.scatter(
            work,
            x=metric_x,
            y=metric_y,
            color=color_arg,
            color_discrete_sequence=palette,
            opacity=0.8,
        )
        return _apply_dash_layout(fig, f"Relationship: {metric_y} vs {metric_x}", theme, metric_x, metric_y)

    if len(num_cols) >= 2:
        corr, _ = compute_correlation_analysis(df)
        if not corr.empty:
            fig = px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
            return _apply_dash_layout(fig, "Correlation Matrix", theme)

    return None
