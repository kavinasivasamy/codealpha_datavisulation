"""
data_explorer.py
Data Exploration Workspace Engine for VizStory.

Provides column profiling, numerical/categorical/datetime classification,
descriptive statistics (mean, median, mode, min, max, std, quartiles),
missing value distribution, correlation analysis, and pattern detection.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def classify_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Classify DataFrame columns into numerical, categorical, datetime, and boolean lists."""
    if df is None or df.empty and len(df.columns) == 0:
        return {"numerical": [], "categorical": [], "datetime": [], "boolean": []}

    boolean_cols = [
        col for col in df.columns if pd.api.types.is_bool_dtype(df[col])
    ]
    datetime_cols = [
        col
        for col in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[col]) and col not in boolean_cols
    ]
    numerical_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
        and col not in boolean_cols
        and col not in datetime_cols
    ]
    categorical_cols = [
        col
        for col in df.columns
        if col not in numerical_cols and col not in datetime_cols and col not in boolean_cols
    ]

    return {
        "numerical": numerical_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "boolean": boolean_cols,
    }


def get_column_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean schema overview table with types, nulls, and unique counts."""
    col_groups = classify_columns(df)
    role_map: Dict[str, str] = {}
    for role, cols in col_groups.items():
        for col in cols:
            role_map[col] = role.capitalize()

    rows: List[Dict[str, Any]] = []
    n_rows = len(df)
    for col in df.columns:
        non_null = int(df[col].notna().sum())
        missing = int(df[col].isna().sum())
        missing_pct = round((missing / n_rows) * 100, 2) if n_rows else 0.0
        unique_cnt = int(df[col].nunique(dropna=True))
        sample_vals = df[col].dropna().astype(str).head(3).tolist()
        rows.append(
            {
                "Column": col,
                "Role": role_map.get(col, "Other"),
                "Data Type": str(df[col].dtype),
                "Non-Null": non_null,
                "Missing": missing,
                "Missing (%)": missing_pct,
                "Unique Values": unique_cnt,
                "Sample Values": ", ".join(sample_vals) if sample_vals else "—",
            }
        )
    return pd.DataFrame(rows)


def compute_numerical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate comprehensive numerical summary statistics:
    Count, Missing, Mean, Median, Mode, Std Dev, Min, Q25, Q75, Max, Skewness, Outlier Count.
    """
    num_cols = classify_columns(df)["numerical"]
    if not num_cols or df.empty:
        return pd.DataFrame()

    records: List[Dict[str, Any]] = []
    for col in num_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        missing = int(df[col].isna().sum())
        if series.empty:
            records.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Missing": missing,
                    "Mean": np.nan,
                    "Median": np.nan,
                    "Mode": np.nan,
                    "Std Dev": np.nan,
                    "Min": np.nan,
                    "Q25": np.nan,
                    "Q75": np.nan,
                    "Max": np.nan,
                    "Skewness": np.nan,
                    "IQR Outliers": 0,
                }
            )
            continue

        modes = series.mode()
        mode_val = float(modes.iloc[0]) if not modes.empty else np.nan
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        iqr = q75 - q25
        if iqr > 0:
            lower = q25 - 1.5 * iqr
            upper = q75 + 1.5 * iqr
            outliers = int(((series < lower) | (series > upper)).sum())
        else:
            outliers = 0

        skew = float(series.skew()) if len(series) >= 3 and series.std(ddof=1) > 0 else 0.0

        records.append(
            {
                "Column": col,
                "Count": int(len(series)),
                "Missing": missing,
                "Mean": round(float(series.mean()), 4),
                "Median": round(float(series.median()), 4),
                "Mode": round(mode_val, 4) if pd.notna(mode_val) else np.nan,
                "Std Dev": round(float(series.std(ddof=1)), 4) if len(series) > 1 else 0.0,
                "Min": round(float(series.min()), 4),
                "Q25": round(q25, 4),
                "Q75": round(q75, 4),
                "Max": round(float(series.max()), 4),
                "Skewness": round(skew, 3),
                "IQR Outliers": outliers,
            }
        )

    return pd.DataFrame(records)


def compute_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate summary statistics for categorical and boolean columns."""
    cols_info = classify_columns(df)
    cat_cols = cols_info["categorical"] + cols_info["boolean"]
    if not cat_cols or df.empty:
        return pd.DataFrame()

    records: List[Dict[str, Any]] = []
    for col in cat_cols:
        series = df[col].dropna()
        missing = int(df[col].isna().sum())
        unique_cnt = int(series.nunique())
        if series.empty:
            records.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Missing": missing,
                    "Unique": 0,
                    "Mode (Top Category)": "—",
                    "Top Frequency": 0,
                    "Top Share (%)": 0.0,
                }
            )
            continue

        vc = series.astype(str).value_counts()
        top_val = str(vc.index[0])
        top_freq = int(vc.iloc[0])
        top_share = round((top_freq / len(series)) * 100, 2)

        records.append(
            {
                "Column": col,
                "Count": int(len(series)),
                "Missing": missing,
                "Unique": unique_cnt,
                "Mode (Top Category)": top_val,
                "Top Frequency": top_freq,
                "Top Share (%)": top_share,
            }
        )
    return pd.DataFrame(records)


def compute_missing_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing value counts and percentages sorted descending."""
    if df is None or len(df.columns) == 0:
        return pd.DataFrame()
    total = len(df)
    rows: List[Dict[str, Any]] = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        pct = round((miss / total) * 100, 2) if total else 0.0
        rows.append(
            {
                "Column": col,
                "Data Type": str(df[col].dtype),
                "Missing Count": miss,
                "Missing (%)": pct,
                "Complete Count": total - miss,
            }
        )
    out = pd.DataFrame(rows).sort_values(
        by=["Missing Count", "Column"], ascending=[False, True]
    )
    return out.reset_index(drop=True)


def compute_correlation_analysis(
    df: pd.DataFrame, method: str = "pearson", min_abs_threshold: float = 0.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation matrix across numerical columns and rank strongest variable pairs.
    Returns (corr_matrix, top_pairs_df).
    """
    num_cols = classify_columns(df)["numerical"]
    if len(num_cols) < 2 or df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Keep only columns with non-zero variance
    valid_cols = [c for c in num_cols if df[c].nunique(dropna=True) > 1]
    if len(valid_cols) < 2:
        return pd.DataFrame(), pd.DataFrame()

    corr_matrix = df[valid_cols].corr(method=method)

    pairs: List[Dict[str, Any]] = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if pd.isna(val):
                continue
            abs_val = abs(float(val))
            if abs_val < min_abs_threshold:
                continue
            strength = (
                "Very Strong"
                if abs_val >= 0.8
                else "Strong"
                if abs_val >= 0.6
                else "Moderate"
                if abs_val >= 0.35
                else "Weak"
            )
            direction = "Positive" if val >= 0 else "Negative"
            pairs.append(
                {
                    "Variable A": cols[i],
                    "Variable B": cols[j],
                    "Correlation": round(float(val), 4),
                    "Abs Correlation": round(abs_val, 4),
                    "Direction": direction,
                    "Strength": strength,
                }
            )

    pairs_df = pd.DataFrame(pairs)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(by="Abs Correlation", ascending=False).reset_index(drop=True)
    return corr_matrix, pairs_df


def detect_dataset_patterns(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Automatically discover factual data quality and statistical patterns in the dataset.
    Every finding is derived directly from computed values.
    """
    patterns: List[Dict[str, str]] = []
    if df is None or df.empty:
        return [{"type": "Warning", "title": "Empty Dataset", "detail": "The active dataset contains 0 rows."}]

    cols_info = classify_columns(df)
    n_rows = len(df)

    # 1. Missing value hotspots
    missing_df = compute_missing_distribution(df)
    high_missing = missing_df[missing_df["Missing (%)"] >= 15.0]
    for _, row in high_missing.head(3).iterrows():
        patterns.append(
            {
                "type": "Data Quality",
                "title": f"High Missing Rate in '{row['Column']}'",
                "detail": f"{int(row['Missing Count']):,} of {n_rows:,} rows ({row['Missing (%)']:.1f}%) are missing.",
            }
        )

    # 2. Constant or near-constant columns
    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        if nunique <= 1:
            patterns.append(
                {
                    "type": "Structure",
                    "title": f"Low-Variance Column '{col}'",
                    "detail": f"Contains only {nunique} distinct non-null value(s), offering minimal analytical differentiation.",
                }
            )

    # 3. High-cardinality identifier columns
    for col in cols_info["categorical"]:
        nunique = df[col].nunique(dropna=True)
        if n_rows >= 20 and (nunique / n_rows) > 0.90:
            patterns.append(
                {
                    "type": "Structure",
                    "title": f"Identifier-Like Column '{col}'",
                    "detail": f"{nunique:,} unique values across {n_rows:,} rows ({(nunique / n_rows) * 100:.1f}% unique). Best excluded from category grouping.",
                }
            )

    # 4. Skewness & outliers in numerical columns
    num_summary = compute_numerical_summary(df)
    if not num_summary.empty:
        skewed = num_summary[num_summary["Skewness"].abs() >= 1.2]
        for _, row in skewed.head(3).iterrows():
            direction = "right-skewed (high-value tail)" if row["Skewness"] > 0 else "left-skewed (low-value tail)"
            patterns.append(
                {
                    "type": "Distribution",
                    "title": f"Skewed Distribution in '{row['Column']}'",
                    "detail": f"Skewness is {row['Skewness']:.2f} ({direction}); Mean ({row['Mean']:,.2f}) vs Median ({row['Median']:,.2f}).",
                }
            )

        outlier_heavy = num_summary[num_summary["IQR Outliers"] > 0].sort_values(by="IQR Outliers", ascending=False)
        for _, row in outlier_heavy.head(2).iterrows():
            pct = (row["IQR Outliers"] / max(row["Count"], 1)) * 100
            patterns.append(
                {
                    "type": "Outliers",
                    "title": f"Outliers Detected in '{row['Column']}'",
                    "detail": f"{int(row['IQR Outliers']):,} observations ({pct:.1f}%) fall outside the 1.5x IQR range.",
                }
            )

    # 5. Strong correlations
    _, pairs_df = compute_correlation_analysis(df, min_abs_threshold=0.55)
    if not pairs_df.empty:
        for _, row in pairs_df.head(3).iterrows():
            patterns.append(
                {
                    "type": "Relationship",
                    "title": f"{row['Strength']} {row['Direction']} Correlation",
                    "detail": f"'{row['Variable A']}' and '{row['Variable B']}' exhibit r = {row['Correlation']:.3f}.",
                }
            )

    # 6. Dominant categories
    cat_summary = compute_categorical_summary(df)
    if not cat_summary.empty:
        dominant = cat_summary[(cat_summary["Unique"] > 1) & (cat_summary["Top Share (%)"] >= 50.0)]
        for _, row in dominant.head(2).iterrows():
            patterns.append(
                {
                    "type": "Concentration",
                    "title": f"Dominant Category in '{row['Column']}'",
                    "detail": f"'{row['Mode (Top Category)']}' accounts for {row['Top Share (%)']:.1f}% ({int(row['Top Frequency']):,} rows) of non-null records.",
                }
            )

    if not patterns:
        patterns.append(
            {
                "type": "Overview",
                "title": "Balanced Dataset Profile",
                "detail": f"Dataset has {n_rows:,} rows across {len(df.columns)} columns with no severe skewness or missing-value bottlenecks.",
            }
        )

    return patterns
