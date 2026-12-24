import os
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Titanic EDA Dashboard | Devixo Task 01",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- BOOTSTRAP 5 + DARK THEME ----------------
st.markdown("""
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
<link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>
:root {
    --primary: #d40e64;
    --primary-dark: #a80a4e;
    --primary-light: #ff4d94;
    --accent: #6811ff;
    --accent-light: #a06bff;
    --success: #22c55e;
    --warning: #f59e0b;
    --danger: #ef4444;
    --info: #0ea5e9;

    --bg: #051b4d;
    --bg-elevated: #0b2a6b;
    --bg-card: #0d3178;
    --bg-hover: #123a8a;
    --border: #1e3a8a;
    --border-strong: #2d4fa3;

    --text: #ffffff;
    --text-soft: #e2e8f0;
    --text-muted: #94a3b8;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background: radial-gradient(ellipse at top, #0b2a6b 0%, #051b4d 60%, #031238 100%);
    color: var(--text);
}

.block-container {
    padding-top: 1.25rem !important;
    max-width: 1440px;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* ---------- Hero banner ---------- */
.hero-banner {
    background: linear-gradient(120deg, #d40e64 0%, #6811ff 55%, #0ea5e9 100%);
    color: #fff;
    padding: 2rem 2.4rem;
    border-radius: 1rem;
    box-shadow: 0 12px 40px rgba(212, 14, 100, 0.45),
                0 0 0 1px rgba(255,255,255,0.08) inset;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::after {
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: rgba(255,255,255,0.10);
    border-radius: 50%;
}
.hero-banner::before {
    content: "";
    position: absolute;
    bottom: -80px; left: 30%;
    width: 200px; height: 200px;
    background: rgba(255,255,255,0.06);
    border-radius: 50%;
}
.hero-banner h1 {
    font-size: 1.8rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
    color: #fff !important;
    position: relative;
    z-index: 1;
}
.hero-banner p {
    margin: 0.4rem 0 0 0;
    font-size: 0.95rem;
    opacity: 0.95;
    color: #fff !important;
    position: relative;
    z-index: 1;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,0,0,0.28);
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.6px;
    margin-top: 12px;
    text-transform: uppercase;
    color: #fff !important;
    border: 1px solid rgba(255,255,255,0.25);
    position: relative;
    z-index: 1;
}

/* ---------- Section titles ---------- */
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text);
    margin: 0.25rem 0 1rem 0;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-title::before {
    content: "";
    width: 4px; height: 20px;
    background: linear-gradient(180deg, var(--primary), var(--accent));
    border-radius: 2px;
}

/* ---------- Cards ---------- */
.card {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 16px rgba(0,0,0,0.25);
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    color: var(--text) !important;
}
.card:hover {
    border-color: var(--primary-light) !important;
    box-shadow: 0 8px 28px rgba(212, 14, 100, 0.20);
}
.card-header {
    background: linear-gradient(90deg, rgba(212,14,100,0.15), rgba(104,17,255,0.15)) !important;
    border-bottom: 1px solid var(--border) !important;
    font-weight: 700;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: var(--text) !important;
    padding: 0.75rem 1.15rem !important;
    border-radius: 14px 14px 0 0 !important;
}
.card-body {
    color: var(--text-soft) !important;
    background: transparent !important;
}

/* ---------- KPI cards ---------- */
.kpi-card {
    background: linear-gradient(135deg, var(--bg-card), var(--bg-elevated));
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    border: 1px solid var(--border);
    box-shadow: 0 4px 16px rgba(0,0,0,0.25);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    position: relative;
    overflow: hidden;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 30px rgba(212, 14, 100, 0.30);
    border-color: var(--primary-light);
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0;
    width: 4px; height: 100%;
    background: linear-gradient(180deg, var(--primary), var(--primary-light));
}
.kpi-card.kpi-accent::before   { background: linear-gradient(180deg, var(--accent), var(--accent-light)); }
.kpi-card.kpi-success::before  { background: linear-gradient(180deg, var(--success), #4ade80); }
.kpi-card.kpi-warning::before  { background: linear-gradient(180deg, var(--warning), #fbbf24); }
.kpi-card.kpi-danger::before   { background: linear-gradient(180deg, var(--danger), #f87171); }

.kpi-icon {
    width: 42px; height: 42px;
    border-radius: 10px;
    background: rgba(212, 14, 100, 0.18);
    color: var(--primary-light);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.15rem;
    margin-bottom: 0.6rem;
    border: 1px solid rgba(212, 14, 100, 0.3);
}
.kpi-card.kpi-accent .kpi-icon {
    background: rgba(104, 17, 255, 0.18);
    color: var(--accent-light);
    border-color: rgba(104, 17, 255, 0.3);
}
.kpi-card.kpi-success .kpi-icon {
    background: rgba(34, 197, 94, 0.18);
    color: #4ade80;
    border-color: rgba(34, 197, 94, 0.3);
}
.kpi-card.kpi-warning .kpi-icon {
    background: rgba(245, 158, 11, 0.18);
    color: #fbbf24;
    border-color: rgba(245, 158, 11, 0.3);
}
.kpi-card.kpi-danger .kpi-icon {
    background: rgba(239, 68, 68, 0.18);
    color: #f87171;
    border-color: rgba(239, 68, 68, 0.3);
}
.kpi-label {
    font-size: 0.7rem;
    color: var(--text-muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    font-weight: 700;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--text) !important;
    margin-top: 2px;
    line-height: 1.15;
}

/* ---------- Insight cards ---------- */
.insight-card {
    background: linear-gradient(90deg, var(--bg-card), var(--bg-elevated));
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: 10px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.7rem;
    display: flex;
    align-items: flex-start;
    gap: 12px;
    transition: all 0.18s ease;
}
.insight-card:hover {
    border-left-color: var(--accent);
    box-shadow: 0 6px 20px rgba(212, 14, 100, 0.22);
    transform: translateX(3px);
}
.insight-num {
    background: linear-gradient(135deg, var(--primary), var(--accent));
    color: #fff !important;
    width: 30px; height: 30px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.82rem;
    font-weight: 700;
    flex-shrink: 0;
    box-shadow: 0 4px 10px rgba(212, 14, 100, 0.35);
}
.insight-text {
    font-size: 0.92rem;
    color: var(--text-soft) !important;
    line-height: 1.55;
}
.insight-text b { color: var(--primary-light) !important; }

/* ---------- Pills ---------- */
.pill {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin: 0 5px 5px 0;
}
.pill-primary { background: rgba(212,14,100,0.20); color: #ff7eb3; border: 1px solid rgba(212,14,100,0.4); }
.pill-success { background: rgba(34,197,94,0.20); color: #4ade80; border: 1px solid rgba(34,197,94,0.4); }
.pill-warning { background: rgba(245,158,11,0.20); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
.pill-danger  { background: rgba(239,68,68,0.20); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }
.pill-info    { background: rgba(14,165,233,0.20); color: #7dd3fc; border: 1px solid rgba(14,165,233,0.4); }

/* ---------- Bootstrap buttons ---------- */
.btn-primary {
    background: linear-gradient(135deg, var(--primary), var(--accent)) !important;
    border: none !important;
    font-weight: 700;
    border-radius: 8px;
    padding: 0.55rem 1.15rem;
    font-size: 0.85rem;
    color: #fff !important;
    transition: all 0.18s ease;
    box-shadow: 0 4px 14px rgba(212, 14, 100, 0.35);
}
.btn-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(212, 14, 100, 0.55);
}
.btn-outline-secondary {
    color: var(--text-soft) !important;
    border: 1px solid var(--border-strong) !important;
    background: transparent !important;
    font-weight: 600;
    border-radius: 8px;
    font-size: 0.85rem;
}
.btn-outline-secondary:hover {
    background: var(--bg-hover) !important;
    color: var(--text) !important;
    border-color: var(--primary-light) !important;
}

/* ---------- Streamlit buttons ---------- */
.stButton > button {
    background: linear-gradient(135deg, var(--primary), var(--accent)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px;
    padding: 0.55rem 1.15rem;
    font-weight: 700;
    font-size: 0.85rem;
    transition: all 0.18s ease;
    box-shadow: 0 4px 14px rgba(212, 14, 100, 0.35);
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(212, 14, 100, 0.55);
    background: linear-gradient(135deg, var(--primary-light), var(--accent-light)) !important;
}
.stButton > button * { color: #fff !important; }

.stDownloadButton > button {
    background: linear-gradient(135deg, var(--success), #16a34a) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px;
    padding: 0.55rem 1.15rem;
    font-weight: 700;
    font-size: 0.85rem;
    box-shadow: 0 4px 14px rgba(34, 197, 94, 0.35);
    transition: all 0.18s ease;
}
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(34, 197, 94, 0.55);
}
.stDownloadButton > button * { color: #fff !important; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b2a6b 0%, #082156 100%) !important;
    border-right: 1px solid var(--border-strong);
}
[data-testid="stSidebar"] * { color: var(--text-soft) !important; }
[data-testid="stSidebar"] h2 {
    font-size: 1rem;
    font-weight: 700;
    color: var(--text) !important;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--primary);
    letter-spacing: 0.3px;
}
[data-testid="stSidebar"] label {
    color: var(--text-soft) !important;
    font-weight: 600;
    font-size: 0.85rem;
}

/* ---------- Multiselect / select ---------- */
[data-baseweb="select"] > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 8px !important;
}
[data-baseweb="select"] * { color: var(--text) !important; }
[data-baseweb="tag"] {
    background: rgba(212, 14, 100, 0.25) !important;
    color: #fff !important;
    border: 1px solid rgba(212, 14, 100, 0.5) !important;
}
[data-baseweb="tag"] span { color: #fff !important; }
[data-baseweb="popover"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-strong) !important;
}
[data-baseweb="popover"] * { color: var(--text) !important; }
[role="option"]:hover { background: var(--bg-hover) !important; }

/* ---------- Slider ---------- */
[data-testid="stSlider"] * { color: var(--text) !important; }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
    background: var(--primary) !important;
}

/* ---------- Metrics ---------- */
[data-testid="stMetric"] {
    background: var(--bg-card);
    padding: 1rem;
    border-radius: 12px;
    border: 1px solid var(--border);
}
[data-testid="stMetricLabel"] {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: var(--text-muted) !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: var(--text) !important;
}

/* ---------- Dataframe ---------- */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--border-strong);
    background: var(--bg-card);
}
[data-testid="stDataFrame"] * { color: var(--text) !important; }
[data-testid="stDataFrame"] thead th {
    color: var(--primary-light) !important;
    background: var(--bg-elevated) !important;
    font-weight: 700 !important;
}

/* ---------- Alerts ---------- */
.stAlert {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px;
    color: var(--text) !important;
}
.stAlert * { color: var(--text) !important; }

/* ---------- Checkbox ---------- */
[data-testid="stCheckbox"] * { color: var(--text-soft) !important; }
[data-testid="stCheckbox"] label { font-weight: 600; }

/* ---------- Caption / footer ---------- */
[data-testid="stCaptionContainer"], .stCaption { color: var(--text-muted) !important; }
.footer-note {
    text-align: center;
    color: var(--text-muted) !important;
    font-size: 0.8rem;
    padding: 1.2rem 0;
    margin-top: 2rem;
    border-top: 1px solid var(--border);
}

/* ---------- Global text color ---------- */
html, body, .stApp, .stApp p, .stApp span, .stApp div, .stApp label,
.stApp li, .stApp a, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp h6 {
    color: var(--text);
}
[data-testid="stMarkdownContainer"] * { color: var(--text) !important; }
[data-testid="stMarkdownContainer"] b,
[data-testid="stMarkdownContainer"] strong {
    color: var(--primary-light) !important;
}

/* White text on gradient elements */
.hero-banner h1, .hero-banner p, .hero-banner span, .hero-badge,
.insight-num { color: #fff !important; }

/* Muted helpers */
.kpi-label { color: var(--text-muted) !important; }
.kpi-value { color: var(--text) !important; }
.insight-text { color: var(--text-soft) !important; }
.footer-note { color: var(--text-muted) !important; }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
CSV = os.path.join("dataset", "titanic.csv")

@st.cache_data
def load_data(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return sns.load_dataset("titanic")

@st.cache_data
def clean_data(df):
    df = df.copy()
    rename_map = {"sibsp": "siblings_spouses", "parch": "parents_children"}
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)
    if "siblings_spouses" not in df.columns: df["siblings_spouses"] = 0
    if "parents_children" not in df.columns: df["parents_children"] = 0
    if "age" in df.columns: df["age"] = df["age"].fillna(df["age"].median())
    if "embarked" in df.columns: df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
    if "embark_town" in df.columns: df["embark_town"] = df["embark_town"].fillna(df["embark_town"].mode()[0])
    if "deck" in df.columns and df["deck"].isna().mean() > 0.75:
        df.drop(columns=["deck"], inplace=True)
    df.drop_duplicates(inplace=True)
    return df

raw_df = load_data(CSV)
df = clean_data(raw_df)

# ---------------- MATPLOTLIB THEME (dark) ----------------
sns.set_style("darkgrid")
plt.rcParams.update({
    "figure.facecolor": "#0d3178",
    "axes.facecolor": "#0b2a6b",
    "axes.edgecolor": "#2d4fa3",
    "axes.grid": True,
    "grid.color": "#1e3a8a",
    "grid.linewidth": 0.6,
    "axes.labelcolor": "#e2e8f0",
    "axes.titlecolor": "#ffffff",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "text.color": "#e2e8f0",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "font.size": 9,
})

PALETTE = ["#ff4d94", "#a06bff", "#0ea5e9", "#22c55e", "#f59e0b", "#f87171"]

# ---------------- HERO BANNER ----------------
st.markdown("""
<div class="hero-banner">
    <h1>Titanic Dataset — Exploratory Data Analysis Dashboard</h1>
    <p>Comprehensive analysis of passenger demographics, fares, and survival patterns</p>
    <span class="hero-badge">Devixo Solutions &middot; AI/ML Internship &middot; Task 01</span>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR FILTERS ----------------
with st.sidebar:
    st.markdown("## Filters")

    sexes = sorted(df["sex"].dropna().unique().tolist())
    sel_sex = st.multiselect("Gender", sexes, default=sexes, key="f_sex")

    classes = sorted(df["pclass"].dropna().unique().tolist())
    sel_class = st.multiselect("Passenger Class", classes, default=classes, key="f_class")

    embarked = sorted(df["embarked"].dropna().unique().tolist())
    sel_embarked = st.multiselect("Embarked Port", embarked, default=embarked, key="f_emb")

    age_min, age_max = float(df["age"].min()), float(df["age"].max())
    sel_age = st.slider("Age Range", age_min, age_max, (age_min, age_max), step=1.0, key="f_age")

    fare_max = float(df["fare"].max())
    sel_fare = st.slider("Maximum Fare (£)", 0.0, fare_max, fare_max, step=5.0, key="f_fare")

    st.markdown("---")
    if st.button("Reset All Filters", use_container_width=True):
        for k in ["f_sex", "f_class", "f_emb", "f_age", "f_fare"]:
            st.session_state.pop(k, None)
        st.rerun()

f = df[
    df["sex"].isin(sel_sex)
    & df["pclass"].isin(sel_class)
    & df["embarked"].isin(sel_embarked)
    & df["age"].between(sel_age[0], sel_age[1])
    & (df["fare"] <= sel_fare)
]

st.sidebar.markdown(
    f'<div class="text-center" style="font-size:0.85rem;color:#e2e8f0;padding:0.6rem;">'
    f'Showing <b style="color:#ff4d94;">{len(f):,}</b> of <b>{len(df):,}</b> records</div>',
    unsafe_allow_html=True,
)

# ---------------- KPI CARDS ----------------
surv_rate = f["survived"].mean() * 100 if len(f) else 0
avg_age = f["age"].mean() if len(f) else 0
avg_fare = f["fare"].mean() if len(f) else 0

st.markdown(f"""
<div class="row g-3 mb-4">
  <div class="col">
    <div class="kpi-card">
      <div class="kpi-icon"><i class="bi bi-people"></i></div>
      <div class="kpi-label">Total Records</div>
      <div class="kpi-value">{len(f):,}</div>
    </div>
  </div>
  <div class="col">
    <div class="kpi-card kpi-accent">
      <div class="kpi-icon"><i class="bi bi-grid-3x3"></i></div>
      <div class="kpi-label">Columns</div>
      <div class="kpi-value">{df.shape[1]}</div>
    </div>
  </div>
  <div class="col">
    <div class="kpi-card kpi-success">
      <div class="kpi-icon"><i class="bi bi-heart-pulse"></i></div>
      <div class="kpi-label">Survival Rate</div>
      <div class="kpi-value">{surv_rate:.1f}%</div>
    </div>
  </div>
  <div class="col">
    <div class="kpi-card kpi-warning">
      <div class="kpi-icon"><i class="bi bi-calendar"></i></div>
      <div class="kpi-label">Average Age</div>
      <div class="kpi-value">{avg_age:.1f} yrs</div>
    </div>
  </div>
  <div class="col">
    <div class="kpi-card kpi-danger">
      <div class="kpi-icon"><i class="bi bi-cash-coin"></i></div>
      <div class="kpi-label">Average Fare</div>
      <div class="kpi-value">£{avg_fare:.2f}</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------- TABS (button-driven) ----------------
TABS = [
    ("Overview", "bi-info-circle"),
    ("Data Quality", "bi-shield-check"),
    ("Distributions", "bi-bar-chart"),
    ("Relationships", "bi-diagram-3"),
    ("Correlation", "bi-activity"),
    ("Statistics", "bi-calculator"),
    ("Insights", "bi-lightbulb"),
    ("Download", "bi-download"),
]

if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Overview"

cols = st.columns(len(TABS))
for i, (name, icon) in enumerate(TABS):
    with cols[i]:
        if st.button(
            name,
            key=f"tabbtn_{name}",
            use_container_width=True,
            type="primary" if st.session_state.active_tab == name else "secondary",
        ):
            st.session_state.active_tab = name

active = st.session_state.active_tab
st.markdown(f'<div class="section-title">{active}</div>', unsafe_allow_html=True)

# ============ OVERVIEW ============
if active == "Overview":
    st.markdown('<div class="card"><div class="card-header">Dataset Preview</div><div class="card-body">', unsafe_allow_html=True)
    st.dataframe(f.head(20), use_container_width=True, height=380)
    st.markdown('</div></div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown('<div class="section-title">Column Information</div>', unsafe_allow_html=True)
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Non-Null": df.notna().sum().values,
            "Unique": df.nunique().values,
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)
    with col2:
        st.markdown('<div class="section-title">Categorical Breakdown</div>', unsafe_allow_html=True)
        for col in ["sex", "pclass", "embarked"]:
            counts = f[col].value_counts()
            pills = "".join([
                f'<span class="pill pill-primary">{k}: {v}</span>'
                for k, v in counts.items()
            ])
            st.markdown(
                f'<div class="card mb-2"><div class="card-header">{col.title()}</div>'
                f'<div class="card-body">{pills}</div></div>',
                unsafe_allow_html=True)

# ============ DATA QUALITY ============
elif active == "Data Quality":
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="card"><div class="card-header">Missing Values (Raw)</div><div class="card-body">', unsafe_allow_html=True)
        miss = raw_df.isna().sum()
        miss = miss[miss > 0].to_frame("Missing")
        miss["Percent"] = (miss["Missing"] / len(raw_df) * 100).round(2)
        st.dataframe(miss, use_container_width=True)
        st.markdown('</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="card-header">Duplicates</div><div class="card-body">', unsafe_allow_html=True)
        st.metric("Raw duplicates", int(raw_df.duplicated().sum()))
        st.metric("After cleaning", int(df.duplicated().sum()))
        st.markdown('</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="card"><div class="card-header">Dataset Shape</div><div class="card-body">', unsafe_allow_html=True)
        st.metric("Raw", f"{raw_df.shape[0]} × {raw_df.shape[1]}")
        st.metric("Cleaned", f"{df.shape[0]} × {df.shape[1]}")
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-header">Cleaning Steps Applied</div><div class="card-body">', unsafe_allow_html=True)
    st.markdown("""
    <ul style="font-size:0.9rem;color:#e2e8f0;line-height:1.85;">
        <li><b>age</b> &rarr; median imputation (robust to outliers)</li>
        <li><b>embarked / embark_town</b> &rarr; mode imputation (categorical)</li>
        <li><b>deck</b> &rarr; column dropped (&gt;75% missing)</li>
        <li><b>Duplicate rows</b> &rarr; removed</li>
        <li><b>Data types</b> &rarr; numeric fields cast to numbers, categories to category</li>
    </ul>
    """, unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)

# ============ DISTRIBUTIONS ============
elif active == "Distributions":
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card"><div class="card-header">Age Distribution</div><div class="card-body">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(f["age"], bins=20, kde=True, color=PALETTE[0], ax=ax)
        ax.set_title("Age Distribution"); ax.set_xlabel("Age"); ax.set_ylabel("Count")
        st.pyplot(fig); plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="card-header">Fare Distribution</div><div class="card-body">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(f["fare"], bins=30, kde=True, color=PALETTE[1], ax=ax)
        ax.set_title("Fare Distribution"); ax.set_xlabel("Fare (£)"); ax.set_ylabel("Count")
        st.pyplot(fig); plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="card"><div class="card-header">Gender Split</div><div class="card-body">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        f["sex"].value_counts().plot.pie(
            autopct="%1.1f%%", colors=[PALETTE[0], PALETTE[2]],
            wedgeprops=dict(width=0.45, edgecolor="#0b2a6b"), ax=ax)
        ax.set_title("Gender Split"); ax.set_ylabel("")
        st.pyplot(fig); plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="card"><div class="card-header">Survival by Class</div><div class="card-body">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=f, x="pclass", hue="survived", palette=["#f87171", "#4ade80"], ax=ax)
        ax.set_title("Survival by Passenger Class")
        ax.set_xlabel("Class"); ax.set_ylabel("Count")
        st.pyplot(fig); plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-header">Passengers by Age Group</div><div class="card-body">', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    df["age_bin"] = pd.cut(df["age"], bins=[0, 10, 20, 30, 40, 50, 60, 70, 90])
    df.groupby("age_bin", observed=True).size().plot(
        kind="line", marker="o", color=PALETTE[1], linewidth=2, ax=ax)
    ax.set_title("Passenger Count by Age Group")
    ax.set_xlabel("Age Group"); ax.set_ylabel("Count")
    st.pyplot(fig); plt.close(fig)
    st.markdown('</div></div>', unsafe_allow_html=True)

# ============ RELATIONSHIPS ============
elif active == "Relationships":
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card"><div class="card-header">Age vs Fare</div><div class="card-body">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=f, x="age", y="fare", hue="survived",
                        palette=["#f87171", "#4ade80"], alpha=0.75, ax=ax)
        ax.set_title("Age vs Fare"); ax.set_xlabel("Age"); ax.set_ylabel("Fare (£)")
        st.pyplot(fig); plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="card-header">Fare by Class</div><div class="card-body">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=f, x="pclass", y="fare",
                    palette=[PALETTE[0], PALETTE[2], PALETTE[1]], ax=ax)
        ax.set_title("Fare by Class"); ax.set_xlabel("Class"); ax.set_ylabel("Fare (£)")
        st.pyplot(fig); plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="card"><div class="card-header">Age by Survival</div><div class="card-body">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.violinplot(data=f, x="survived", y="age",
                       palette=["#f87171", "#4ade80"], inner="quartile", ax=ax)
        ax.set_title("Age by Survival")
        ax.set_xlabel("Survived (0=No, 1=Yes)"); ax.set_ylabel("Age")
        st.pyplot(fig); plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="card"><div class="card-header">Average Fare by Class</div><div class="card-body">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        f.groupby("pclass", observed=True)["fare"].mean().plot(
            kind="bar", color=PALETTE[3], ax=ax)
        ax.set_title("Average Fare by Class")
        ax.set_xlabel("Class"); ax.set_ylabel("Avg Fare (£)")
        ax.tick_params(axis='x', rotation=0)
        st.pyplot(fig); plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-header">Pair Plot</div><div class="card-body">', unsafe_allow_html=True)
    if st.checkbox("Show Pair Plot (may take a few seconds)"):
        cols_p = [c for c in ["age", "fare", "siblings_spouses", "parents_children", "survived"] if c in f.columns]
        pair = sns.pairplot(f[cols_p], hue="survived", diag_kind="kde",
                            palette=["#f87171", "#4ade80"], height=2.2)
        for axp in pair.axes.flatten():
            if axp is not None:
                axp.set_facecolor("#0b2a6b")
        pair.fig.patch.set_facecolor("#0d3178")
        st.pyplot(pair.fig)
    st.markdown('</div></div>', unsafe_allow_html=True)

# ============ CORRELATION ============
elif active == "Correlation":
    num = f.select_dtypes(include=np.number)
    corr = num.corr()
    st.markdown('<div class="card"><div class="card-header">Correlation Heatmap</div><div class="card-body">', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                linewidths=0.5, center=0, vmin=-1, vmax=1, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap of Numerical Features")
    st.pyplot(fig); plt.close(fig)
    st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Strongest Correlations</div>', unsafe_allow_html=True)
    pairs = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
                 .stack().sort_values(key=abs, ascending=False).head(6))
    for pair, val in pairs.items():
        color = "success" if val > 0 else "danger"
        direction = "positive" if val > 0 else "negative"
        st.markdown(
            f'<div class="card mb-2"><div class="card-body py-2 px-3">'
            f'<b>{pair[0]}</b> &harr; <b>{pair[1]}</b> &nbsp; '
            f'<span class="pill pill-{color}">{direction} {val:.3f}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

# ============ STATISTICS ============
elif active == "Statistics":
    num = f.select_dtypes(include=np.number)
    st.markdown('<div class="card"><div class="card-header">Descriptive Statistics</div><div class="card-body">', unsafe_allow_html=True)
    stats = pd.DataFrame({
        "Mean": f[num.columns].mean(),
        "Median": f[num.columns].median(),
        "Mode": f[num.columns].mode().iloc[0],
        "Min": f[num.columns].min(),
        "Max": f[num.columns].max(),
        "Range": f[num.columns].max() - f[num.columns].min(),
        "Std": f[num.columns].std(),
        "Variance": f[num.columns].var(),
    }).round(2)
    st.dataframe(stats, use_container_width=True)
    st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-header">Interpretation</div><div class="card-body">', unsafe_allow_html=True)
    st.markdown(f"""
    <ul style="font-size:0.9rem;color:#e2e8f0;line-height:1.85;">
        <li><b>Mean age</b> = {f['age'].mean():.1f} years &mdash; average passenger age</li>
        <li><b>Median fare</b> = £{f['fare'].median():.2f} &mdash; robust to outliers</li>
        <li><b>Fare standard deviation</b> = £{f['fare'].std():.2f} &mdash; very high variation in prices</li>
        <li><b>Maximum fare</b> = £{f['fare'].max():.2f} &mdash; expensive outliers exist</li>
        <li><b>Age range</b> = {f['age'].min():.0f}&ndash;{f['age'].max():.0f} years &mdash; broad demographic coverage</li>
    </ul>
    """, unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)

# ============ INSIGHTS ============
elif active == "Insights":
    if len(f) == 0:
        st.markdown(
            '<div class="alert alert-warning" role="alert" '
            'style="background:#3b2a00;color:#fbbf24;border:1px solid #f59e0b;">'
            'No records match the current filters. Adjust the sidebar to continue.</div>',
            unsafe_allow_html=True)
    else:
        female = f[f["sex"] == "female"]
        male = f[f["sex"] == "male"]
        c1_avg = f[f["pclass"] == 1]["fare"].mean() if (f["pclass"] == 1).any() else 0
        c3_avg = f[f["pclass"] == 3]["fare"].mean() if (f["pclass"] == 3).any() else 0
        alone = ((f["siblings_spouses"] == 0) & (f["parents_children"] == 0)).sum()

        insights = [
            f"Overall survival rate is <b>{f['survived'].mean()*100:.1f}%</b> "
            f"({int(f['survived'].sum())} of {len(f)} passengers).",
            f"Female survival <b>{female['survived'].mean()*100:.1f}%</b> vs "
            f"male <b>{male['survived'].mean()*100:.1f}%</b> &mdash; gender is the strongest predictor.",
            f"1st-class average fare <b>£{c1_avg:.2f}</b> vs 3rd-class "
            f"<b>£{c3_avg:.2f}</b> ({c1_avg/max(c3_avg,1e-9):.1f}x higher).",
            f"Median age <b>{f['age'].median():.1f} years</b> &mdash; roughly normal distribution.",
            f"Fare is heavily right-skewed: mean £{f['fare'].mean():.2f} vs median £{f['fare'].median():.2f}.",
            f"Most common class: <b>Class {f['pclass'].value_counts().idxmax()}</b> "
            f"({f['pclass'].value_counts().max()} passengers).",
            f"Most common embarkation port: <b>{f['embark_town'].value_counts().idxmax()}</b>.",
            f"Travelling alone: <b>{alone}</b> passengers ({alone/len(f)*100:.1f}%).",
            f"Highest-variation feature: <b>Fare</b> (std = £{f['fare'].std():.2f}).",
            f"Age range spans <b>{f['age'].min():.0f}&ndash;{f['age'].max():.0f}</b> years.",
        ]
        for i, text in enumerate(insights, 1):
            st.markdown(
                f'<div class="insight-card">'
                f'<div class="insight-num">{i}</div>'
                f'<div class="insight-text">{text}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

# ============ DOWNLOAD ============
elif active == "Download":
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card"><div class="card-header">Filtered Dataset</div><div class="card-body">', unsafe_allow_html=True)
        st.download_button(
            "Download Filtered CSV",
            data=f.to_csv(index=False).encode("utf-8"),
            file_name="titanic_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown('</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="card-header">Statistics Summary</div><div class="card-body">', unsafe_allow_html=True)
        buf = io.StringIO()
        f.describe().to_csv(buf)
        st.download_button(
            "Download Statistics CSV",
            data=buf.getvalue().encode("utf-8"),
            file_name="titanic_stats.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-header">Active Filters</div><div class="card-body">', unsafe_allow_html=True)
    st.markdown(f"""
        <span class="pill pill-primary">Gender: {', '.join(map(str, sel_sex)) or 'None'}</span>
        <span class="pill pill-success">Class: {', '.join(map(str, sel_class)) or 'None'}</span>
        <span class="pill pill-warning">Port: {', '.join(map(str, sel_embarked)) or 'None'}</span>
        <span class="pill pill-info">Age: {sel_age[0]:.0f} &ndash; {sel_age[1]:.0f}</span>
        <span class="pill pill-danger">Max Fare: £{sel_fare:.0f}</span>
        <br><br>
        <b>Records matched:</b> {len(f):,} / {len(df):,}
    """, unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown(
    '<div class="footer-note">Built with Streamlit &amp; Bootstrap 5 &middot; '
    'Devixo Solutions AI/ML Internship &middot; Task 01</div>',
    unsafe_allow_html=True,
)