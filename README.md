# VIZSTORY — Data Visualization & Storytelling Studio

> **"See the Data. Discover the Story. Make Better Decisions."**

VizStory is a full-stack interactive **Data Visualization, Exploratory Analytics, and Automated Data Storytelling** platform built with **Python, Streamlit, Pandas, NumPy, Matplotlib, Seaborn, and Plotly**. It transforms raw CSV and Excel datasets—including messy web-scraped outputs—into interactive dashboards, publication-grade charts, factual narrative insights, and downloadable PDF/HTML reports.

---

## Key Capabilities

| Module | Highlights |
| :--- | :--- |
| **1. Data Import Center** | Upload CSV, TSV, and multi-sheet Excel (`.xlsx`/`.xls`) files. Automatic encoding fallback (`utf-8`, `cp1252`, `latin1`), smart web-scraping parser (`$1,299.00`, `4.7/5`, `1,250+`, `15%`, dates), missing-value & duplicate detection, and one-click hygiene controls. |
| **2. Data Exploration Workspace** | Schema & data-type profiling, full descriptive statistics (**Mean, Median, Mode, Min, Max, Std Dev, Quartiles, Skewness, IQR Outliers**), missing-value breakdown, Pearson/Spearman/Kendall correlation analysis, and automated pattern discovery. |
| **3. Visualization Studio** | Dual-engine builder (**Plotly Interactive** + **Matplotlib/Seaborn Static**) supporting **10 chart types**: Bar, Line, Pie, Donut, Histogram, Scatter, Box Plot, Heatmap, Area Chart, and Correlation Matrix. Customize titles, axis labels, legends, aggregation, grouping, and color palettes. Export as **PNG** or **Interactive HTML**, or pin to your report. |
| **4. Interactive Analytics Dashboard** | Real-time KPI cards and coordinated 2×2 visuals (Trend, Category Comparison, Distribution, Variable Relationship) driven by dynamic date-range, category, and numeric range filters. |
| **5. Data Storytelling Module** | Converts computed statistical findings directly from the active dataset into structured narrative chapters answering *which category leads, what trends exist, which variables correlate strongly, and where anomalies occur*—with zero fabricated numbers. |
| **6. Comparison & Insights** | Category benchmarking tables & charts, side-by-side normalized numerical comparisons, and Top/Bottom extreme-record inspection. |
| **7. Report Generator** | Compiles dataset metadata, statistical summaries, storytelling chapters, pinned studio charts, and auto-generated figures into downloadable **PDF** and standalone **HTML** reports, plus individual PNG chart downloads. |

---

## Project Structure

```text
codealpha_datavisulation/
├── app.py                     # Main Streamlit application, SaaS dark-navy/light UI & router
├── data_loader.py             # CSV/Excel ingestion, web-scraped data normalization & cleaning
├── data_explorer.py           # Column classification, descriptive stats, correlations & patterns
├── visualization_engine.py    # 10-chart Plotly & Matplotlib/Seaborn rendering + PNG/HTML export
├── dashboard.py               # Dynamic filtering, live KPI calculation & dashboard figures
├── storytelling.py            # Automated data-driven narrative & comparative benchmarking
├── report_generator.py        # Downloadable PDF (fpdf2) & standalone HTML report builder
├── requirements.txt           # Python dependencies (Streamlit Community Cloud compatible)
├── README.md                  # Documentation & deployment guide
├── .streamlit/
│   └── config.toml            # Dark navy theme & upload configuration
├── data/
│   ├── web_scraped_ecommerce_products.csv   # Sample web-scraped dataset
│   └── saas_sales_performance.csv           # Sample time-series SaaS dataset
├── temp_uploads/              # Temporary cache for uploaded user datasets
└── assets/
    └── screenshots/           # Application screenshots
```

---

## Local Setup & Running

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd codealpha_datavisulation
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch VizStory
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including `app.py`, all `.py` modules, `requirements.txt`, `.streamlit/config.toml`, and `data/`) to **GitHub**.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **New app** and select:
   - **Repository:** `<your-username>/<your-repo>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**. Streamlit Community Cloud automatically installs packages from `requirements.txt` and launches the studio.

---

## Tech Stack

- **Frontend / App Framework:** Streamlit
- **Data Manipulation:** Pandas, NumPy
- **Visualizations:** Plotly, Matplotlib, Seaborn
- **Excel & PDF Exports:** OpenPyXL, FPDF2, Pillow

---

## Application Screenshots

Screenshots of the running application are stored in `assets/screenshots/`.
