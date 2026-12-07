"""
storytelling.py
Automated Data Storytelling & Comparative Insights Engine for VizStory.

Computes genuine statistical findings directly from the active dataset and
translates them into narrative chapters paired with visual ChartSpecs.
Never generates fabricated or hardcoded numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_explorer import (
    classify_columns,
    compute_correlation_analysis,
    compute_numerical_summary,
)
from visualization_engine import ChartSpec


@dataclass
class StoryChapter:
    """Represents one visual storytelling chapter with narrative + chart."""

    question: str
    headline: str
    narrative: str
    key_metric_label: str
    key_metric_value: str
    confidence_note: str
    chart_spec: Optional[ChartSpec] = None
    highlight_type: str = "insight"  # "leader", "trend", "relationship", "anomaly", "summary"


def _fmt_num(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:,.2f}M"
    if abs(val) >= 1_000:
        return f"{val:,.1f}"
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:,.2f}"


def generate_data_story(
    df: pd.DataFrame,
    focus_metric: Optional[str] = None,
    focus_category: Optional[str] = None,
    focus_date: Optional[str] = None,
    theme: str = "dark",
) -> Tuple[str, List[StoryChapter]]:
    """
    Generate an executive narrative summary and a sequence of data-backed StoryChapters.
    Every number and claim is computed strictly from `df`.
    """
    if df is None or df.empty:
        return (
            "The uploaded dataset contains no rows to analyze.",
            [],
        )

    cols_info = classify_columns(df)
    num_cols = cols_info["numerical"]
    cat_cols = [
        c for c in cols_info["categorical"]
        if 1 < df[c].nunique(dropna=True) <= max(50, int(len(df) * 0.5))
    ] or cols_info["categorical"]
    date_cols = cols_info["datetime"]

    metric = focus_metric if (focus_metric in num_cols) else (num_cols[0] if num_cols else None)
    category = focus_category if (focus_category in cat_cols) else (cat_cols[0] if cat_cols else None)
    date_col = focus_date if (focus_date in date_cols) else (date_cols[0] if date_cols else None)

    chapters: List[StoryChapter] = []
    summary_bullets: List[str] = []

    # --- Chapter 1: Category Performance ---
    if category and metric:
        work = df.dropna(subset=[category, metric]).copy()
        if not work.empty and work[category].nunique() >= 2:
            grp = (
                work.groupby(category)[metric]
                .agg(["count", "sum", "mean", "median"])
                .sort_values(by="sum", ascending=False)
            )
            top_name = str(grp.index[0])
            top_sum = float(grp.iloc[0]["sum"])
            top_mean = float(grp.iloc[0]["mean"])
            bottom_name = str(grp.index[-1])
            bottom_sum = float(grp.iloc[-1]["sum"])
            bottom_mean = float(grp.iloc[-1]["mean"])
            total_sum = float(grp["sum"].sum())
            top_share = (top_sum / total_sum * 100) if total_sum != 0 else 0.0

            mean_gap_pct = (
                ((top_mean - bottom_mean) / abs(bottom_mean)) * 100
                if bottom_mean != 0
                else 0.0
            )
            narrative = (
                f"Across {len(grp):,} distinct segments in '{category}', **{top_name}** leads in total '{metric}' "
                f"with **{_fmt_num(top_sum)}** ({top_share:.1f}% of the total, average {_fmt_num(top_mean)} per record). "
                f"In contrast, **{bottom_name}** records the lowest cumulative '{metric}' at **{_fmt_num(bottom_sum)}** "
                f"(average {_fmt_num(bottom_mean)})."
            )
            if bottom_mean != 0:
                narrative += f" On a per-record average basis, the top performer exceeds the lowest segment by {mean_gap_pct:,.1f}%."

            chapters.append(
                StoryChapter(
                    question="Which category performs best?",
                    headline=f"'{top_name}' Leads '{category}' by {top_share:.1f}% Share",
                    narrative=narrative,
                    key_metric_label=f"Top {category}",
                    key_metric_value=f"{top_name} ({_fmt_num(top_sum)})",
                    confidence_note=f"Calculated across {len(work):,} non-null records.",
                    chart_spec=ChartSpec(
                        chart_type="Bar Chart",
                        x_col=category,
                        y_col=metric,
                        aggregation="Sum",
                        title=f"Total {metric} by {category}",
                        theme=theme,
                        top_n=12,
                    ),
                    highlight_type="leader",
                )
            )
            summary_bullets.append(
                f"**Top Segment:** '{top_name}' contributes {top_share:.1f}% of total '{metric}' within '{category}'."
            )
    elif category:
        vc = df[category].dropna().astype(str).value_counts()
        if len(vc) >= 2:
            top_name = str(vc.index[0])
            top_cnt = int(vc.iloc[0])
            top_share = top_cnt / int(vc.sum()) * 100
            chapters.append(
                StoryChapter(
                    question="Which category appears most frequently?",
                    headline=f"'{top_name}' Dominates '{category}' ({top_share:.1f}%)",
                    narrative=(
                        f"'{top_name}' is the most frequent value in '{category}', appearing **{top_cnt:,} times** "
                        f"({top_share:.1f}% of {int(vc.sum()):,} non-null records), outnumbering the least common category "
                        f"'{vc.index[-1]}' ({int(vc.iloc[-1]):,} records)."
                    ),
                    key_metric_label="Most Common Category",
                    key_metric_value=f"{top_name} ({top_share:.1f}%)",
                    confidence_note=f"Based on {int(vc.sum()):,} observations.",
                    chart_spec=ChartSpec(
                        chart_type="Donut Chart",
                        x_col=category,
                        aggregation="Count",
                        title=f"Share of Records by {category}",
                        theme=theme,
                        top_n=10,
                    ),
                    highlight_type="leader",
                )
            )

    # --- Chapter 2: Trend Analysis ---
    if date_col and metric:
        work = df.dropna(subset=[date_col, metric]).sort_values(by=date_col).copy()
        if len(work) >= 3:
            work["_period"] = work[date_col].dt.to_period("M").dt.to_timestamp()
            period_df = work.groupby("_period")[metric].sum().reset_index()
            if len(period_df) < 3:
                period_df = work.groupby(date_col)[metric].sum().reset_index().rename(columns={date_col: "_period"})

            if len(period_df) >= 2:
                first_val = float(period_df[metric].iloc[0])
                last_val = float(period_df[metric].iloc[-1])
                peak_idx = int(period_df[metric].idxmax())
                trough_idx = int(period_df[metric].idxmin())
                peak_dt = period_df.loc[peak_idx, "_period"].strftime("%Y-%m-%d")
                peak_val = float(period_df.loc[peak_idx, metric])
                trough_dt = period_df.loc[trough_idx, "_period"].strftime("%Y-%m-%d")
                trough_val = float(period_df.loc[trough_idx, metric])

                x_idx = np.arange(len(period_df), dtype=float)
                slope = float(np.polyfit(x_idx, period_df[metric].to_numpy(dtype=float), 1)[0])
                pct_change = ((last_val - first_val) / abs(first_val) * 100) if first_val != 0 else 0.0
                direction = "upward" if slope > 0 else "downward" if slope < 0 else "flat"

                narrative = (
                    f"Over {len(period_df)} time intervals in '{date_col}', '{metric}' shows an overall **{direction} trajectory** "
                    f"({pct_change:+.1f}% from first to latest period). "
                    f"The highest peak occurred around **{peak_dt}** at **{_fmt_num(peak_val)}**, while the lowest point was "
                    f"**{trough_dt}** at **{_fmt_num(trough_val)}**."
                )
                chapters.append(
                    StoryChapter(
                        question="What trends are visible over time?",
                        headline=f"{direction.capitalize()} '{metric}' Trend ({pct_change:+.1f}% Net Change)",
                        narrative=narrative,
                        key_metric_label="Peak Period",
                        key_metric_value=f"{peak_dt} ({_fmt_num(peak_val)})",
                        confidence_note=f"Measured across {len(period_df)} chronological periods.",
                        chart_spec=ChartSpec(
                            chart_type="Area Chart",
                            x_col=date_col,
                            y_col=metric,
                            aggregation="Sum",
                            title=f"{metric} Chronological Trajectory",
                            theme=theme,
                        ),
                        highlight_type="trend",
                    )
                )
                summary_bullets.append(
                    f"**Temporal Trend:** '{metric}' moved {pct_change:+.1f}% across the observed timeframe, peaking on {peak_dt}."
                )
    elif metric:
        s = pd.to_numeric(df[metric], errors="coerce").dropna()
        if len(s) >= 5:
            mean_v = float(s.mean())
            med_v = float(s.median())
            skew_v = float(s.skew()) if s.std() > 0 else 0.0
            skew_label = "right-skewed" if skew_v > 0.5 else "left-skewed" if skew_v < -0.5 else "roughly symmetric"
            narrative = (
                f"Without a timestamp column, '{metric}' distribution reveals a **{skew_label}** profile (skewness = {skew_v:.2f}). "
                f"The typical record sits near a median of **{_fmt_num(med_v)}** (mean **{_fmt_num(mean_v)}**), spanning from "
                f"**{_fmt_num(float(s.min()))}** to **{_fmt_num(float(s.max()))}**."
            )
            chapters.append(
                StoryChapter(
                    question="What distribution patterns are visible?",
                    headline=f"'{metric}' Exhibits a {skew_label.title()} Spread",
                    narrative=narrative,
                    key_metric_label="Median vs Mean",
                    key_metric_value=f"{_fmt_num(med_v)} / {_fmt_num(mean_v)}",
                    confidence_note=f"Evaluated on {len(s):,} valid numeric values.",
                    chart_spec=ChartSpec(
                        chart_type="Histogram",
                        x_col=metric,
                        title=f"Distribution Profile of {metric}",
                        theme=theme,
                    ),
                    highlight_type="trend",
                )
            )

    # --- Chapter 3: Variable Relationships ---
    corr_matrix, pairs_df = compute_correlation_analysis(df)
    if not pairs_df.empty:
        top_pair = pairs_df.iloc[0]
        var_a = str(top_pair["Variable A"])
        var_b = str(top_pair["Variable B"])
        r_val = float(top_pair["Correlation"])
        strength = str(top_pair["Strength"])
        direction = str(top_pair["Direction"]).lower()

        narrative = (
            f"Correlation analysis identifies **{var_a}** and **{var_b}** as the strongest linked pair with a "
            f"**{strength.lower()} {direction}** Pearson correlation (**r = {r_val:.3f}**). "
        )
        if abs(r_val) >= 0.6:
            narrative += (
                f"As '{var_a}' increases, '{var_b}' tends to move strongly in the "
                f"{'same' if r_val > 0 else 'opposite'} direction, explaining roughly {(r_val ** 2) * 100:.1f}% of shared linear variance."
            )
        else:
            narrative += "No single pair exhibits extreme multicollinearity, suggesting variables capture distinct signals."

        chapters.append(
            StoryChapter(
                question="Which variables have strong relationships?",
                headline=f"{strength} Link Between '{var_a}' and '{var_b}' (r = {r_val:.2f})",
                narrative=narrative,
                key_metric_label="Strongest Pearson r",
                key_metric_value=f"{r_val:.3f}",
                confidence_note=f"Evaluated across {len(corr_matrix)} numerical features.",
                chart_spec=ChartSpec(
                    chart_type="Scatter Plot",
                    x_col=var_a,
                    y_col=var_b,
                    color_col=category,
                    title=f"Relationship: {var_b} vs {var_a} (r = {r_val:.2f})",
                    theme=theme,
                ),
                highlight_type="relationship",
            )
        )
        summary_bullets.append(
            f"**Key Relationship:** '{var_a}' and '{var_b}' show a {strength.lower()} {direction} correlation (r = {r_val:.3f})."
        )

    # --- Chapter 4: Unusual Values / Outliers ---
    num_summary = compute_numerical_summary(df)
    if not num_summary.empty:
        outlier_rows = num_summary.sort_values(by="IQR Outliers", ascending=False)
        top_out = outlier_rows.iloc[0]
        out_col = str(top_out["Column"])
        out_cnt = int(top_out["IQR Outliers"])
        cnt_total = max(int(top_out["Count"]), 1)
        out_pct = out_cnt / cnt_total * 100

        if out_cnt > 0:
            s_out = pd.to_numeric(df[out_col], errors="coerce").dropna()
            q25, q75 = float(s_out.quantile(0.25)), float(s_out.quantile(0.75))
            iqr = q75 - q25
            upper_bound = q75 + 1.5 * iqr
            lower_bound = q25 - 1.5 * iqr
            narrative = (
                f"Using the standard 1.5x IQR rule, **{out_col}** contains **{out_cnt:,} unusual observation(s)** "
                f"({out_pct:.1f}% of valid entries) falling outside [{_fmt_num(lower_bound)}, {_fmt_num(upper_bound)}]. "
                f"Observed extremes reach a minimum of **{_fmt_num(float(top_out['Min']))}** and a maximum of "
                f"**{_fmt_num(float(top_out['Max']))}** compared to a median of **{_fmt_num(float(top_out['Median']))}**."
            )
            headline = f"{out_cnt:,} Outliers Detected in '{out_col}' ({out_pct:.1f}%)"
        else:
            narrative = (
                f"Across all {len(num_summary)} numerical columns, no extreme observations fall outside the 1.5x IQR bounds. "
                f"In '{out_col}', values stay tightly bounded between **{_fmt_num(float(top_out['Min']))}** and "
                f"**{_fmt_num(float(top_out['Max']))}**."
            )
            headline = "Clean Numerical Range With Zero IQR Outliers"

        chapters.append(
            StoryChapter(
                question="Are there any unusual values or anomalies?",
                headline=headline,
                narrative=narrative,
                key_metric_label="IQR Outliers",
                key_metric_value=f"{out_cnt:,} in {out_col}",
                confidence_note="Evaluated using 1.5x Interquartile Range bounds.",
                chart_spec=ChartSpec(
                    chart_type="Box Plot",
                    x_col=category if category else None,
                    y_col=out_col,
                    title=f"Spread & Outliers in {out_col}",
                    theme=theme,
                ),
                highlight_type="anomaly",
            )
        )
        if out_cnt > 0:
            summary_bullets.append(
                f"**Outlier Alert:** '{out_col}' has {out_cnt:,} extreme records ({out_pct:.1f}%) beyond 1.5x IQR bounds."
            )

    # --- Executive Summary ---
    total_missing = int(df.isna().sum().sum())
    total_cells = df.shape[0] * df.shape[1]
    completeness = ((total_cells - total_missing) / total_cells * 100) if total_cells else 0.0
    dups = int(df.duplicated().sum())

    exec_intro = (
        f"Analyzed **{len(df):,} records** across **{len(df.columns)} attributes** "
        f"({len(num_cols)} numerical, {len(cols_info['categorical'])} categorical, {len(date_cols)} datetime) "
        f"with **{completeness:.1f}% overall data completeness** and **{dups:,} duplicate rows**."
    )
    if summary_bullets:
        exec_summary = exec_intro + "\n\n" + "\n".join(f"- {b}" for b in summary_bullets)
    else:
        exec_summary = exec_intro

    return exec_summary, chapters


def build_category_comparison_table(
    df: pd.DataFrame, category_col: str, metric_col: str
) -> pd.DataFrame:
    """Build detailed multi-metric comparison table across categories."""
    if df is None or df.empty or category_col not in df.columns or metric_col not in df.columns:
        return pd.DataFrame()
    work = df.dropna(subset=[category_col, metric_col]).copy()
    if work.empty:
        return pd.DataFrame()
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna(subset=[metric_col])
    if work.empty:
        return pd.DataFrame()

    grp = (
        work.groupby(category_col)[metric_col]
        .agg(["count", "sum", "mean", "median", "min", "max", "std"])
        .reset_index()
    )
    total_sum = grp["sum"].sum()
    grp["Share (%)"] = (grp["sum"] / total_sum * 100).round(2) if total_sum != 0 else 0.0
    grp = grp.rename(
        columns={
            category_col: "Category",
            "count": "Records",
            "sum": f"Total {metric_col}",
            "mean": f"Avg {metric_col}",
            "median": f"Median {metric_col}",
            "min": "Min",
            "max": "Max",
            "std": "Std Dev",
        }
    )
    return grp.sort_values(by=f"Total {metric_col}", ascending=False).reset_index(drop=True)


def build_numerical_comparison_table(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Compare selected numerical columns side-by-side (min, max, mean, median, std, range, CV%)."""
    rows: List[Dict[str, Any]] = []
    for col in columns:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        mean_v = float(s.mean())
        std_v = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        cv_pct = (std_v / abs(mean_v) * 100) if mean_v != 0 else 0.0
        rows.append(
            {
                "Variable": col,
                "Valid Count": int(len(s)),
                "Min": round(float(s.min()), 3),
                "Median": round(float(s.median()), 3),
                "Mean": round(mean_v, 3),
                "Max": round(float(s.max()), 3),
                "Range": round(float(s.max() - s.min()), 3),
                "Std Dev": round(std_v, 3),
                "CV (%)": round(cv_pct, 1),
            }
        )
    return pd.DataFrame(rows)
