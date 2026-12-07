"""
visualization_engine.py
Dual-Engine Visualization Studio for VizStory.

Supports 10 core chart types across both interactive Plotly and publication-grade
Matplotlib/Seaborn engines, with theme awareness (Dark Navy & Light), custom titles,
axis labels, legends, grouping, aggregation, and high-DPI PNG / HTML export.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from data_explorer import classify_columns

CHART_TYPES = [
    "Bar Chart",
    "Line Chart",
    "Pie Chart",
    "Donut Chart",
    "Histogram",
    "Scatter Plot",
    "Box Plot",
    "Heatmap",
    "Area Chart",
    "Correlation Matrix",
]

AGGREGATIONS = ["Mean", "Sum", "Median", "Count", "Min", "Max", "None (Raw)"]

PALETTES: Dict[str, List[str]] = {
    "VizStory Indigo & Violet": ["#6366F1", "#3B82F6", "#8B5CF6", "#06B6D4", "#EC4899", "#10B981", "#F59E0B", "#A855F7"],
    "Oceanic Blue": ["#38BDF8", "#3B82F6", "#1D4ED8", "#0EA5E9", "#06B6D4", "#818CF8", "#2DD4BF", "#60A5FA"],
    "Aurora Neon": ["#A855F7", "#EC4899", "#06B6D4", "#22C55E", "#FACC15", "#F97316", "#6366F1", "#14B8A6"],
    "Emerald & Slate": ["#10B981", "#14B8A6", "#3B82F6", "#6366F1", "#84CC16", "#0EA5E9", "#F59E0B", "#64748B"],
}


@dataclass
class ChartSpec:
    """Configuration object describing a chart to render or export."""

    chart_type: str
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    color_col: Optional[str] = None
    aggregation: str = "Mean"
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    show_legend: bool = True
    palette_name: str = "VizStory Indigo & Violet"
    theme: str = "dark"
    top_n: int = 15
    bins: int = 25
    show_values: bool = False


def get_theme_tokens(theme: str) -> Dict[str, str]:
    """Return consistent styling tokens for dark navy or light mode."""
    if theme == "light":
        return {
            "bg": "#FFFFFF",
            "paper_bg": "#F8FAFC",
            "text": "#0F172A",
            "muted": "#475569",
            "grid": "rgba(148, 163, 184, 0.25)",
            "border": "#E2E8F0",
            "accent": "#4F46E5",
            "colorscale": "PuBu",
        }
    return {
        "bg": "#0F172A",
        "paper_bg": "#0B1120",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "grid": "rgba(148, 163, 184, 0.14)",
        "border": "#1E293B",
        "accent": "#818CF8",
        "colorscale": "Viridis",
    }


def _apply_agg(series_or_df: pd.DataFrame, x_col: str, y_col: Optional[str], color_col: Optional[str], agg: str, top_n: int) -> pd.DataFrame:
    """Aggregate DataFrame for Bar, Line, Area, Pie, and Donut charts."""
    group_cols = [x_col]
    if color_col and color_col != x_col and color_col in series_or_df.columns:
        group_cols.append(color_col)

    work = series_or_df.dropna(subset=[x_col]).copy()
    if work.empty:
        return work

    if agg == "Count" or not y_col or y_col not in work.columns:
        out = work.groupby(group_cols, dropna=False).size().reset_index(name="Count")
        val_col = "Count"
    elif agg == "None (Raw)":
        cols_keep = list(dict.fromkeys(group_cols + [y_col]))
        out = work[cols_keep].dropna(subset=[y_col]).copy()
        val_col = y_col
    else:
        agg_map = {"Mean": "mean", "Sum": "sum", "Median": "median", "Min": "min", "Max": "max"}
        func = agg_map.get(agg, "mean")
        work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
        out = work.groupby(group_cols, dropna=False)[y_col].agg(func).reset_index()
        val_col = y_col

    # Limit high-cardinality non-datetime X categories to top_n by value
    if not pd.api.types.is_datetime64_any_dtype(out[x_col]) and not pd.api.types.is_numeric_dtype(out[x_col]):
        totals = out.groupby(x_col)[val_col].sum().sort_values(ascending=False)
        if len(totals) > top_n:
            keep_cats = set(totals.head(top_n).index)
            out = out[out[x_col].isin(keep_cats)]

    # Sort chronologically if datetime, else by value descending for categorical bars/pies
    if pd.api.types.is_datetime64_any_dtype(out[x_col]):
        out = out.sort_values(by=x_col)
    elif pd.api.types.is_numeric_dtype(out[x_col]):
        out = out.sort_values(by=x_col)
    else:
        order = out.groupby(x_col)[val_col].sum().sort_values(ascending=False).index.tolist()
        out[x_col] = pd.Categorical(out[x_col], categories=order, ordered=True)
        out = out.sort_values(by=x_col)

    return out


def _default_title(spec: ChartSpec) -> str:
    if spec.title.strip():
        return spec.title.strip()
    if spec.chart_type == "Correlation Matrix":
        return "Numerical Feature Correlation Matrix"
    if spec.chart_type == "Heatmap":
        if spec.x_col and spec.y_col:
            return f"Heatmap: {spec.x_col} vs {spec.y_col}"
        return "Multi-Variable Heatmap"
    if spec.chart_type == "Histogram":
        return f"Distribution of {spec.x_col}"
    if spec.y_col:
        if spec.chart_type in {"Bar Chart", "Line Chart", "Area Chart", "Pie Chart", "Donut Chart"} and spec.aggregation != "None (Raw)":
            return f"{spec.aggregation} of {spec.y_col} by {spec.x_col}"
        return f"{spec.y_col} vs {spec.x_col}"
    return f"{spec.chart_type} of {spec.x_col or 'Dataset'}"


def _style_plotly_fig(fig: go.Figure, spec: ChartSpec, default_x: str = "", default_y: str = "") -> go.Figure:
    tokens = get_theme_tokens(spec.theme)
    title = _default_title(spec)
    x_title = spec.x_label.strip() or default_x
    y_title = spec.y_label.strip() or default_y

    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color=tokens["text"], family="Inter, Segoe UI, sans-serif"), x=0.02, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=tokens["bg"],
        font=dict(color=tokens["text"], family="Inter, Segoe UI, sans-serif", size=12),
        showlegend=spec.show_legend,
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.35)" if spec.theme == "dark" else "rgba(248, 250, 252, 0.85)",
            bordercolor=tokens["border"],
            borderwidth=1,
            font=dict(color=tokens["text"]),
        ),
        margin=dict(l=48, r=28, t=58, b=48),
        hoverlabel=dict(bgcolor=tokens["paper_bg"], font_color=tokens["text"], bordercolor=tokens["accent"]),
    )
    fig.update_xaxes(
        title_text=x_title if spec.chart_type not in {"Pie Chart", "Donut Chart"} else "",
        gridcolor=tokens["grid"],
        zerolinecolor=tokens["grid"],
        tickfont=dict(color=tokens["muted"]),
        title_font=dict(color=tokens["text"]),
    )
    fig.update_yaxes(
        title_text=y_title if spec.chart_type not in {"Pie Chart", "Donut Chart"} else "",
        gridcolor=tokens["grid"],
        zerolinecolor=tokens["grid"],
        tickfont=dict(color=tokens["muted"]),
        title_font=dict(color=tokens["text"]),
    )
    return fig


def build_plotly_chart(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    """Build an interactive Plotly figure for the given ChartSpec."""
    if df is None or df.empty:
        raise ValueError("Cannot render chart: dataset is empty.")

    palette = PALETTES.get(spec.palette_name, PALETTES["VizStory Indigo & Violet"])
    tokens = get_theme_tokens(spec.theme)
    cols_info = classify_columns(df)
    ctype = spec.chart_type

    x_col = spec.x_col
    y_col = spec.y_col
    color_col = spec.color_col if spec.color_col and spec.color_col != "None" else None

    if ctype == "Correlation Matrix":
        num_cols = [c for c in cols_info["numerical"] if df[c].nunique(dropna=True) > 1]
        if len(num_cols) < 2:
            raise ValueError("Correlation Matrix requires at least 2 numerical columns with variance.")
        corr = df[num_cols].corr().round(2)
        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
        )
        return _style_plotly_fig(fig, spec, "", "")

    if ctype == "Heatmap":
        if not x_col or not y_col:
            raise ValueError("Heatmap requires both X-axis and Y-axis columns.")
        work = df.dropna(subset=[x_col, y_col]).copy()
        if color_col and pd.api.types.is_numeric_dtype(work[color_col]):
            piv = work.pivot_table(index=y_col, columns=x_col, values=color_col, aggfunc="mean")
        else:
            piv = pd.crosstab(work[y_col], work[x_col])
        if piv.empty:
            raise ValueError("Not enough valid combinations to build a heatmap.")
        if piv.shape[0] > spec.top_n:
            piv = piv.iloc[:spec.top_n]
        if piv.shape[1] > spec.top_n:
            piv = piv.iloc[:, :spec.top_n]
        fig = px.imshow(piv, text_auto=True, aspect="auto", color_continuous_scale="Blues" if spec.theme == "light" else "Viridis")
        return _style_plotly_fig(fig, spec, x_col, y_col)

    if not x_col or x_col not in df.columns:
        raise ValueError("Please select a valid X-axis column.")

    if ctype == "Histogram":
        work = df.dropna(subset=[x_col]).copy()
        fig = px.histogram(
            work,
            x=x_col,
            color=color_col,
            nbins=spec.bins,
            marginal="box" if not color_col else None,
            color_discrete_sequence=palette,
            opacity=0.88,
        )
        return _style_plotly_fig(fig, spec, x_col, "Count")

    if ctype == "Box Plot":
        target_y = y_col or x_col
        use_x = x_col if (y_col and y_col != x_col) else None
        work = df.dropna(subset=[target_y]).copy()
        if use_x and work[use_x].nunique() > spec.top_n:
            top_cats = work[use_x].value_counts().head(spec.top_n).index
            work = work[work[use_x].isin(top_cats)]
        fig = px.box(
            work,
            x=use_x,
            y=target_y,
            color=color_col or use_x,
            points="outliers",
            color_discrete_sequence=palette,
        )
        return _style_plotly_fig(fig, spec, use_x or "", target_y)

    if ctype == "Scatter Plot":
        if not y_col or y_col not in df.columns:
            raise ValueError("Scatter Plot requires both X-axis and Y-axis columns.")
        work = df.dropna(subset=[x_col, y_col]).copy()
        fig = px.scatter(
            work,
            x=x_col,
            y=y_col,
            color=color_col,
            color_discrete_sequence=palette,
            opacity=0.82,
        )
        fig.update_traces(marker=dict(size=8, line=dict(width=0.6, color=tokens["bg"])))
        return _style_plotly_fig(fig, spec, x_col, y_col)

    if ctype in {"Pie Chart", "Donut Chart"}:
        agg_df = _apply_agg(df, x_col, y_col, None, spec.aggregation, min(spec.top_n, 12))
        val_col = "Count" if (spec.aggregation == "Count" or not y_col) else y_col
        agg_df = agg_df[agg_df[val_col] >= 0]
        if agg_df.empty:
            raise ValueError("No positive values available for Pie/Donut chart.")
        hole = 0.52 if ctype == "Donut Chart" else 0.0
        fig = px.pie(
            agg_df,
            names=x_col,
            values=val_col,
            hole=hole,
            color_discrete_sequence=palette,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        return _style_plotly_fig(fig, spec, "", "")

    if ctype == "Bar Chart":
        agg_df = _apply_agg(df, x_col, y_col, color_col, spec.aggregation, spec.top_n)
        val_col = "Count" if (spec.aggregation == "Count" or not y_col) else y_col
        fig = px.bar(
            agg_df,
            x=x_col,
            y=val_col,
            color=color_col,
            barmode="group" if color_col else "relative",
            text_auto=".2s" if spec.show_values else False,
            color_discrete_sequence=palette,
        )
        return _style_plotly_fig(fig, spec, x_col, val_col)

    if ctype == "Line Chart":
        agg_df = _apply_agg(df, x_col, y_col, color_col, spec.aggregation, spec.top_n)
        val_col = "Count" if (spec.aggregation == "Count" or not y_col) else y_col
        fig = px.line(
            agg_df,
            x=x_col,
            y=val_col,
            color=color_col,
            markers=True,
            color_discrete_sequence=palette,
        )
        fig.update_traces(line=dict(width=2.6))
        return _style_plotly_fig(fig, spec, x_col, val_col)

    if ctype == "Area Chart":
        agg_df = _apply_agg(df, x_col, y_col, color_col, spec.aggregation, spec.top_n)
        val_col = "Count" if (spec.aggregation == "Count" or not y_col) else y_col
        fig = px.area(
            agg_df,
            x=x_col,
            y=val_col,
            color=color_col,
            color_discrete_sequence=palette,
        )
        return _style_plotly_fig(fig, spec, x_col, val_col)

    raise ValueError(f"Unsupported chart type: {ctype}")


def build_matplotlib_chart(df: pd.DataFrame, spec: ChartSpec, dpi: int = 160) -> Tuple[plt.Figure, bytes]:
    """
    Build a publication-ready Matplotlib/Seaborn figure and return (fig, png_bytes).
    Used both for Static Seaborn/Matplotlib preview mode and universal PNG / PDF report export.
    """
    if df is None or df.empty:
        raise ValueError("Cannot render chart: dataset is empty.")

    tokens = get_theme_tokens(spec.theme)
    palette = PALETTES.get(spec.palette_name, PALETTES["VizStory Indigo & Violet"])
    cols_info = classify_columns(df)
    ctype = spec.chart_type

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.edgecolor": tokens["border"],
            "axes.linewidth": 0.9,
        }
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=dpi)
    fig.patch.set_facecolor(tokens["paper_bg"])
    ax.set_facecolor(tokens["bg"])
    ax.tick_params(colors=tokens["muted"], labelsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color(tokens["border"])

    x_col = spec.x_col
    y_col = spec.y_col
    color_col = spec.color_col if spec.color_col and spec.color_col != "None" else None
    default_x = x_col or ""
    default_y = y_col or ""

    if ctype == "Correlation Matrix":
        num_cols = [c for c in cols_info["numerical"] if df[c].nunique(dropna=True) > 1]
        if len(num_cols) < 2:
            plt.close(fig)
            raise ValueError("Correlation Matrix requires at least 2 numerical columns.")
        corr = df[num_cols].corr()
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            linecolor=tokens["paper_bg"],
            ax=ax,
            annot_kws={"size": 8},
        )
        cbar = ax.collections[0].colorbar
        if cbar:
            cbar.ax.tick_params(colors=tokens["muted"])
        default_x, default_y = "", ""

    elif ctype == "Heatmap":
        if not x_col or not y_col:
            plt.close(fig)
            raise ValueError("Heatmap requires X-axis and Y-axis columns.")
        work = df.dropna(subset=[x_col, y_col]).copy()
        if color_col and pd.api.types.is_numeric_dtype(work[color_col]):
            piv = work.pivot_table(index=y_col, columns=x_col, values=color_col, aggfunc="mean")
        else:
            piv = pd.crosstab(work[y_col], work[x_col])
        piv = piv.iloc[:spec.top_n, :spec.top_n]
        sns.heatmap(
            piv.fillna(0),
            annot=piv.shape[0] <= 12 and piv.shape[1] <= 12,
            fmt=".1f",
            cmap="mako" if spec.theme == "dark" else "YlGnBu",
            ax=ax,
            linewidths=0.4,
        )
        cbar = ax.collections[0].colorbar
        if cbar:
            cbar.ax.tick_params(colors=tokens["muted"])

    elif ctype == "Histogram":
        work = df.dropna(subset=[x_col]).copy()
        sns.histplot(
            data=work,
            x=x_col,
            hue=color_col,
            bins=spec.bins,
            kde=True,
            palette=palette if color_col else None,
            color=palette[0],
            ax=ax,
        )
        default_y = "Count"

    elif ctype == "Box Plot":
        target_y = y_col or x_col
        use_x = x_col if (y_col and y_col != x_col) else None
        work = df.dropna(subset=[target_y]).copy()
        if use_x and work[use_x].nunique() > spec.top_n:
            top_cats = work[use_x].value_counts().head(spec.top_n).index
            work = work[work[use_x].isin(top_cats)]
        hue_col = color_col or use_x
        n_hue = max(1, int(work[hue_col].nunique())) if hue_col else 1
        pal_slice = (palette * ((n_hue // len(palette)) + 1))[:n_hue]
        sns.boxplot(
            data=work,
            x=use_x,
            y=target_y,
            hue=hue_col,
            palette=pal_slice if hue_col else None,
            color=None if hue_col else palette[0],
            ax=ax,
            legend=bool(color_col),
        )
        default_x, default_y = use_x or "", target_y

    elif ctype == "Scatter Plot":
        work = df.dropna(subset=[x_col, y_col]).copy()
        n_hue = max(1, int(work[color_col].nunique())) if color_col else 1
        pal_slice = (palette * ((n_hue // len(palette)) + 1))[:n_hue]
        sns.scatterplot(
            data=work,
            x=x_col,
            y=y_col,
            hue=color_col,
            palette=pal_slice if color_col else None,
            color=None if color_col else palette[0],
            alpha=0.82,
            s=55,
            ax=ax,
        )

    elif ctype in {"Pie Chart", "Donut Chart"}:
        agg_df = _apply_agg(df, x_col, y_col, None, spec.aggregation, min(spec.top_n, 10))
        val_col = "Count" if (spec.aggregation == "Count" or not y_col) else y_col
        agg_df = agg_df[agg_df[val_col] > 0]
        if agg_df.empty:
            plt.close(fig)
            raise ValueError("No positive values available for Pie/Donut chart.")
        colors = (palette * ((len(agg_df) // len(palette)) + 1))[: len(agg_df)]
        wedge_props = {"width": 0.48, "edgecolor": tokens["paper_bg"], "linewidth": 2} if ctype == "Donut Chart" else {"edgecolor": tokens["paper_bg"], "linewidth": 2}
        wedges, texts, autotexts = ax.pie(
            agg_df[val_col],
            labels=agg_df[x_col].astype(str),
            autopct="%1.1f%%",
            startangle=140,
            colors=colors,
            wedgeprops=wedge_props,
            textprops={"color": tokens["text"], "fontsize": 8.5},
        )
        for at in autotexts:
            at.set_color("#FFFFFF")
            at.set_fontweight("bold")
        ax.axis("equal")
        default_x, default_y = "", ""

    elif ctype == "Bar Chart":
        agg_df = _apply_agg(df, x_col, y_col, color_col, spec.aggregation, spec.top_n)
        val_col = "Count" if (spec.aggregation == "Count" or not y_col) else y_col
        n_hue = max(1, int(agg_df[color_col].nunique())) if color_col else 1
        pal_slice = (palette * ((n_hue // len(palette)) + 1))[:n_hue]
        sns.barplot(
            data=agg_df,
            x=x_col,
            y=val_col,
            hue=color_col,
            palette=pal_slice if color_col else None,
            color=None if color_col else palette[0],
            errorbar=None,
            ax=ax,
        )
        default_y = val_col

    elif ctype == "Line Chart":
        agg_df = _apply_agg(df, x_col, y_col, color_col, spec.aggregation, spec.top_n)
        val_col = "Count" if (spec.aggregation == "Count" or not y_col) else y_col
        n_hue = max(1, int(agg_df[color_col].nunique())) if color_col else 1
        pal_slice = (palette * ((n_hue // len(palette)) + 1))[:n_hue]
        sns.lineplot(
            data=agg_df,
            x=x_col,
            y=val_col,
            hue=color_col,
            palette=pal_slice if color_col else None,
            color=None if color_col else palette[0],
            marker="o",
            linewidth=2.2,
            ax=ax,
        )
        default_y = val_col

    elif ctype == "Area Chart":
        agg_df = _apply_agg(df, x_col, y_col, color_col, spec.aggregation, spec.top_n)
        val_col = "Count" if (spec.aggregation == "Count" or not y_col) else y_col
        if color_col:
            for idx, (grp_name, grp_df) in enumerate(agg_df.groupby(color_col)):
                c = palette[idx % len(palette)]
                ax.plot(grp_df[x_col].astype(str) if not pd.api.types.is_numeric_dtype(grp_df[x_col]) and not pd.api.types.is_datetime64_any_dtype(grp_df[x_col]) else grp_df[x_col], grp_df[val_col], label=str(grp_name), color=c, linewidth=2)
                ax.fill_between(range(len(grp_df)) if not pd.api.types.is_numeric_dtype(grp_df[x_col]) and not pd.api.types.is_datetime64_any_dtype(grp_df[x_col]) else grp_df[x_col], grp_df[val_col], alpha=0.25, color=c)
        else:
            x_vals = agg_df[x_col]
            if not pd.api.types.is_numeric_dtype(x_vals) and not pd.api.types.is_datetime64_any_dtype(x_vals):
                x_pos = np.arange(len(agg_df))
                ax.plot(x_pos, agg_df[val_col], color=palette[0], linewidth=2.2)
                ax.fill_between(x_pos, agg_df[val_col], color=palette[0], alpha=0.28)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(x_vals.astype(str), rotation=30, ha="right")
            else:
                ax.plot(x_vals, agg_df[val_col], color=palette[0], linewidth=2.2)
                ax.fill_between(x_vals, agg_df[val_col], color=palette[0], alpha=0.28)
        default_y = val_col

    # Formatting labels & legend
    title = _default_title(spec)
    ax.set_title(title, color=tokens["text"], fontsize=13, fontweight="bold", pad=14, loc="left")
    if ctype not in {"Pie Chart", "Donut Chart", "Correlation Matrix"}:
        ax.set_xlabel(spec.x_label.strip() or default_x, color=tokens["text"], fontsize=10, labelpad=8)
        ax.set_ylabel(spec.y_label.strip() or default_y, color=tokens["text"], fontsize=10, labelpad=8)
        ax.grid(True, linestyle="--", alpha=0.25, color=tokens["muted"])
        if len(ax.get_xticklabels()) > 5:
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    leg = ax.get_legend()
    if leg is not None:
        if not spec.show_legend:
            leg.remove()
        else:
            leg.get_frame().set_facecolor(tokens["paper_bg"])
            leg.get_frame().set_edgecolor(tokens["border"])
            for txt in leg.get_texts():
                txt.set_color(tokens["text"])

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    buf.seek(0)
    png_bytes = buf.getvalue()
    return fig, png_bytes
