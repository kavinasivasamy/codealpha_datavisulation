"""
data_loader.py
Data Import Center & Smart Preprocessing Engine for VizStory.

Handles CSV and Excel file ingestion, encoding fallback, messy web-scraped
dataset normalization (currency strings, percentages, numeric strings with commas,
date parsing), duplicate & missing-value diagnostics, and dataset registry management.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TEMP_UPLOAD_DIR = BASE_DIR / "temp_uploads"


def ensure_directories() -> None:
    """Ensure required data and temporary upload folders exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class DatasetMetadata:
    """Structured metadata describing an imported dataset."""

    name: str
    source_type: str  # "uploaded", "sample", "workspace"
    file_format: str
    file_size_bytes: int
    rows: int
    columns: int
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    memory_usage_mb: float
    loaded_at: str
    sheet_name: Optional[str] = None
    cleaning_notes: List[str] = field(default_factory=list)


def _format_bytes(num_bytes: int) -> str:
    """Return human-readable file size string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024**2):.2f} MB"


def clean_column_names(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Standardize column headers while preserving readability.
    Drops completely empty unnamed index columns commonly produced by web scrapers.
    """
    notes: List[str] = []
    cleaned = df.copy()

    # Drop auto-generated Unnamed index columns if they look like sequential indices
    unnamed_cols = [
        c for c in cleaned.columns if str(c).strip().lower().startswith("unnamed:")
    ]
    for col in unnamed_cols:
        series = cleaned[col]
        if series.isna().all():
            cleaned = cleaned.drop(columns=[col])
            notes.append(f"Dropped empty column '{col}'.")
        elif pd.api.types.is_integer_dtype(series) and (
            series.reset_index(drop=True).equals(pd.Series(range(len(series))))
        ):
            cleaned = cleaned.drop(columns=[col])
            notes.append(f"Dropped redundant index column '{col}'.")

    # Strip whitespace and deduplicate column names
    seen: Dict[str, int] = {}
    new_cols: List[str] = []
    for col in cleaned.columns:
        base = re.sub(r"\s+", " ", str(col).strip()) or "Column"
        if base in seen:
            seen[base] += 1
            unique_name = f"{base}_{seen[base]}"
            notes.append(f"Renamed duplicate column '{base}' to '{unique_name}'.")
            new_cols.append(unique_name)
        else:
            seen[base] = 0
            new_cols.append(base)
    cleaned.columns = new_cols
    return cleaned, notes


def smart_coerce_web_scraped_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Intelligently detect and parse common web-scraped string patterns:
    - Currency strings ($1,299.99, €49.50, £19.99, ₹1,499)
    - Comma-formatted numbers (1,240, 3,500+)
    - Percentage strings (45.2%)
    - Rating strings ("4.5 out of 5", "4.8/5")
    - ISO / common date strings
    Only converts a column when >= 70% of non-null values cleanly match.
    """
    notes: List[str] = []
    result = df.copy()

    currency_re = re.compile(r"^[\$\€\£\¥\₹]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d+)?$|^[\$\€\£\¥\₹]?\s*-?\d+(?:\.\d+)?$")
    pct_re = re.compile(r"^-?\d+(?:\.\d+)?\s*%$")
    rating_re = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:/|out of)\s*\d+(?:\.\d+)?$", re.IGNORECASE)
    plus_num_re = re.compile(r"^(\d{1,3}(?:,\d{3})+|\d+)\+$")

    for col in result.columns:
        if not (pd.api.types.is_object_dtype(result[col]) or pd.api.types.is_string_dtype(result[col])):
            continue

        series = result[col].astype(str).str.strip()
        non_null_mask = result[col].notna() & (~series.isin(["", "nan", "None", "null", "N/A", "NA", "-"]))
        non_null = series[non_null_mask]
        if len(non_null) < 3:
            continue

        sample = non_null.head(200)

        # 1. Check currency / comma-separated numbers
        curr_matches = sample.apply(lambda x: bool(currency_re.match(x.replace(" ", ""))))
        if curr_matches.mean() >= 0.75:
            cleaned_vals = (
                result[col]
                .astype(str)
                .str.replace(r"[\$\€\£\¥\₹,\s]", "", regex=True)
            )
            numeric = pd.to_numeric(cleaned_vals, errors="coerce")
            if numeric.notna().sum() >= 0.70 * len(non_null):
                result[col] = numeric
                notes.append(f"Parsed currency/formatted numeric values in '{col}'.")
                continue

        # 2. Check percentages
        pct_matches = sample.apply(lambda x: bool(pct_re.match(x)))
        if pct_matches.mean() >= 0.75:
            cleaned_vals = result[col].astype(str).str.replace("%", "", regex=False).str.strip()
            numeric = pd.to_numeric(cleaned_vals, errors="coerce")
            if numeric.notna().sum() >= 0.70 * len(non_null):
                result[col] = numeric
                notes.append(f"Converted percentage strings to numeric in '{col}'.")
                continue

        # 3. Check ratings ("4.5 out of 5", "4.2/5")
        rating_matches = sample.apply(lambda x: bool(rating_re.match(x)))
        if rating_matches.mean() >= 0.75:
            extracted = result[col].astype(str).str.extract(rating_re)[0]
            numeric = pd.to_numeric(extracted, errors="coerce")
            if numeric.notna().sum() >= 0.70 * len(non_null):
                result[col] = numeric
                notes.append(f"Extracted numeric rating scores from '{col}'.")
                continue

        # 4. Check "1,200+" style counts
        plus_matches = sample.apply(lambda x: bool(plus_num_re.match(x)))
        if plus_matches.mean() >= 0.75:
            cleaned_vals = (
                result[col]
                .astype(str)
                .str.replace("+", "", regex=False)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            numeric = pd.to_numeric(cleaned_vals, errors="coerce")
            if numeric.notna().sum() >= 0.70 * len(non_null):
                result[col] = numeric
                notes.append(f"Parsed count strings in '{col}'.")
                continue

        # 5. Check datetime strings (avoid converting pure numbers or short codes)
        col_lower = col.lower()
        looks_like_date_col = any(
            kw in col_lower for kw in ["date", "time", "timestamp", "created", "updated", "scraped", "month", "year", "day"]
        )
        has_date_sep = sample.str.contains(r"[-/T:]", regex=True).mean() >= 0.70
        if looks_like_date_col or has_date_sep:
            try:
                parsed_dates = pd.to_datetime(result[col], errors="coerce", format="mixed")
            except TypeError:
                parsed_dates = pd.to_datetime(result[col], errors="coerce")
            if parsed_dates.notna().sum() >= 0.75 * len(non_null):
                result[col] = parsed_dates
                notes.append(f"Parsed datetime column '{col}'.")

    # Normalize standard missing placeholders in remaining object columns
    for col in result.select_dtypes(include=["object", "string"]).columns:
        result[col] = result[col].replace(
            {"": np.nan, "N/A": np.nan, "NA": np.nan, "null": np.nan, "None": np.nan, "nan": np.nan}
        )

    return result, notes


def read_csv_with_fallback(raw_bytes: bytes) -> Tuple[pd.DataFrame, str]:
    """Read CSV bytes trying common encodings and automatic delimiter detection."""
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1", "iso-8859-1"]
    last_error: Optional[Exception] = None

    for enc in encodings:
        try:
            text_sample = raw_bytes[:8192].decode(enc)
            # Detect delimiter cleanly
            sep = ","
            if "\t" in text_sample and text_sample.count("\t") > text_sample.count(","):
                sep = "\t"
            elif ";" in text_sample and text_sample.count(";") > text_sample.count(","):
                sep = ";"
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, sep=sep)
            return df, enc
        except Exception as exc:
            last_error = exc
            continue

    raise ValueError(f"Unable to decode CSV file with supported encodings. Details: {last_error}")


def get_excel_sheet_names(raw_bytes: bytes) -> List[str]:
    """Return sheet names for an uploaded Excel workbook."""
    excel_file = pd.ExcelFile(io.BytesIO(raw_bytes))
    return list(excel_file.sheet_names)


def load_dataset_from_bytes(
    raw_bytes: bytes,
    filename: str,
    source_type: str = "uploaded",
    sheet_name: Optional[str] = None,
    smart_clean: bool = True,
    persist_temp: bool = True,
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """
    Load a CSV or Excel dataset from bytes, apply optional smart web-scraping normalization,
    compute comprehensive metadata, and optionally cache uploaded file in temp_uploads/.
    """
    ensure_directories()
    if not raw_bytes:
        raise ValueError(f"The file '{filename}' is empty (0 bytes).")

    ext = Path(filename).suffix.lower()
    notes: List[str] = []

    if ext in {".csv", ".tsv", ".txt"}:
        df, used_encoding = read_csv_with_fallback(raw_bytes)
        file_format = "CSV" if ext != ".tsv" else "TSV"
        notes.append(f"Decoded using {used_encoding} encoding.")
    elif ext in {".xlsx", ".xls"}:
        excel_file = pd.ExcelFile(io.BytesIO(raw_bytes))
        target_sheet = sheet_name or excel_file.sheet_names[0]
        df = pd.read_excel(excel_file, sheet_name=target_sheet)
        file_format = "Excel"
        sheet_name = str(target_sheet)
        notes.append(f"Loaded Excel sheet '{sheet_name}'.")
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Please upload CSV or Excel (.xlsx/.xls) files.")

    if df.empty and len(df.columns) == 0:
        raise ValueError(f"The dataset '{filename}' contains no columns or rows.")

    df, header_notes = clean_column_names(df)
    notes.extend(header_notes)

    if smart_clean and not df.empty:
        df, coerce_notes = smart_coerce_web_scraped_columns(df)
        notes.extend(coerce_notes)

    if persist_temp and source_type == "uploaded":
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)
        temp_path = TEMP_UPLOAD_DIR / safe_name
        try:
            temp_path.write_bytes(raw_bytes)
        except OSError:
            pass

    missing_cells = int(df.isna().sum().sum())
    total_cells = int(df.shape[0] * df.shape[1]) if df.shape[0] and df.shape[1] else 0
    missing_pct = round((missing_cells / total_cells) * 100, 2) if total_cells else 0.0
    duplicate_rows = int(df.duplicated().sum()) if not df.empty else 0
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024**2), 3)

    metadata = DatasetMetadata(
        name=filename,
        source_type=source_type,
        file_format=file_format,
        file_size_bytes=len(raw_bytes),
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        missing_cells=missing_cells,
        missing_pct=missing_pct,
        duplicate_rows=duplicate_rows,
        memory_usage_mb=memory_mb,
        loaded_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        sheet_name=sheet_name,
        cleaning_notes=notes,
    )
    return df, metadata


def load_dataset_from_path(
    file_path: Path,
    source_type: str = "sample",
    sheet_name: Optional[str] = None,
    smart_clean: bool = True,
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """Load a CSV or Excel dataset from a local filesystem path."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    raw_bytes = path.read_bytes()
    return load_dataset_from_bytes(
        raw_bytes=raw_bytes,
        filename=path.name,
        source_type=source_type,
        sheet_name=sheet_name,
        smart_clean=smart_clean,
        persist_temp=False,
    )


def discover_local_datasets() -> Dict[str, Dict[str, Any]]:
    """
    Discover sample datasets in data/ and previously uploaded/workspace datasets
    in temp_uploads/ and the workspace root.
    """
    ensure_directories()
    found: Dict[str, Dict[str, Any]] = {}
    supported_exts = {".csv", ".xlsx", ".xls", ".tsv"}

    scan_targets = [
        (DATA_DIR, "Built-in Sample"),
        (TEMP_UPLOAD_DIR, "Uploaded Cache"),
        (BASE_DIR, "Workspace Root"),
    ]

    for directory, label in scan_targets:
        if not directory.exists():
            continue
        for item in sorted(directory.iterdir()):
            if item.is_file() and item.suffix.lower() in supported_exts:
                display_key = f"{item.name} ({label})"
                found[display_key] = {
                    "path": item,
                    "label": label,
                    "size_str": _format_bytes(item.stat().st_size),
                    "source_type": "sample" if directory == DATA_DIR else "workspace",
                }
    return found


def handle_missing_and_duplicates(
    df: pd.DataFrame,
    drop_duplicates: bool = False,
    missing_strategy: str = "Keep as-is",
) -> Tuple[pd.DataFrame, str]:
    """
    Apply user-selected data hygiene operations without mutating the original DataFrame.
    Strategies: 'Keep as-is', 'Drop rows with any missing', 'Fill numeric with median & categorical with mode',
    'Fill numeric with mean & categorical with Unknown'.
    """
    cleaned = df.copy()
    actions: List[str] = []

    if drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        removed = before - len(cleaned)
        actions.append(f"Removed {removed} duplicate row(s).")

    if missing_strategy == "Drop rows with any missing":
        before = len(cleaned)
        cleaned = cleaned.dropna().reset_index(drop=True)
        removed = before - len(cleaned)
        actions.append(f"Dropped {removed} row(s) containing missing values.")
    elif missing_strategy == "Fill numeric with median & categorical with mode":
        num_cols = cleaned.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if cleaned[col].isna().any():
                med = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(0 if pd.isna(med) else med)
        cat_cols = cleaned.select_dtypes(exclude=[np.number, "datetime64[ns]", "datetimetz"]).columns
        for col in cat_cols:
            if cleaned[col].isna().any():
                modes = cleaned[col].mode(dropna=True)
                fill_val = modes.iloc[0] if not modes.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)
        actions.append("Imputed numeric nulls with median and categorical nulls with mode.")
    elif missing_strategy == "Fill numeric with mean & categorical with Unknown":
        num_cols = cleaned.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if cleaned[col].isna().any():
                avg = cleaned[col].mean()
                cleaned[col] = cleaned[col].fillna(0 if pd.isna(avg) else avg)
        cat_cols = cleaned.select_dtypes(exclude=[np.number, "datetime64[ns]", "datetimetz"]).columns
        for col in cat_cols:
            if cleaned[col].isna().any():
                cleaned[col] = cleaned[col].fillna("Unknown")
        actions.append("Imputed numeric nulls with mean and categorical nulls with 'Unknown'.")

    summary = " ".join(actions) if actions else "No cleaning transformations applied."
    return cleaned, summary
