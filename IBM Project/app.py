from __future__ import annotations

import math
import os
import random
import re
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EduBot AI — Study Assistant & Education Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #1E3A8A 0%, #2563EB 55%, #0D9488 100%);
        color: #FFFFFF;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.3rem;
        box-shadow: 0 10px 25px rgba(30, 58, 138, 0.16);
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.93;
        margin: 0;
        line-height: 1.45;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.32);
        color: #FFFFFF;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .kpi-card.teal { border-top-color: #0D9488; }
    .kpi-card.indigo { border-top-color: #4F46E5; }
    .kpi-card.amber { border-top-color: #D97706; }
    .kpi-card.rose { border-top-color: #E11D48; }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-note {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.3rem;
    }
    /* Section Card */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    /* Flashcard */
    .flashcard {
        background: linear-gradient(145deg, #FFFFFF 0%, #EFF6FF 100%);
        border: 2px solid #BFDBFE;
        border-radius: 18px;
        padding: 2.2rem 2rem;
        text-align: center;
        min-height: 220px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        box-shadow: 0 10px 24px rgba(37, 99, 235, 0.09);
        margin: 0.8rem 0 1rem 0;
    }
    .flashcard.answer {
        background: linear-gradient(145deg, #ECFDF5 0%, #F0FDFA 100%);
        border-color: #5EEAD4;
    }
    .flashcard-tag {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #2563EB;
        background: #DBEAFE;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 1rem;
    }
    .flashcard.answer .flashcard-tag {
        color: #0F766E;
        background: #CCFBF1;
    }
    .flashcard-text {
        font-size: 1.22rem;
        font-weight: 600;
        color: #0F172A;
        line-height: 1.5;
        max-width: 720px;
    }
    /* Quiz Box */
    .quiz-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    }
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #F1F5F9;
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, #1E3A8A, #0D9488);
        color: #FFFFFF;
        padding: 1rem 1.1rem;
        border-radius: 12px;
        margin-bottom: 0.8rem;
    }
    .sidebar-brand h3 {
        margin: 0;
        font-size: 1.2rem;
        font-weight: 800;
    }
    .sidebar-brand p {
        margin: 0.25rem 0 0 0;
        font-size: 0.8rem;
        opacity: 0.9;
    }
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Constants & Domain Metadata
# ---------------------------------------------------------------------------
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edu.csv")

NUMERIC_COLS = [
    "GNP",
    "Population",
    "Edu_prime",
    "Edu_lower_second",
    "Edu_second",
    "Edu_post_second",
    "Unemp",
]

INDICATOR_META: dict[str, dict[str, Any]] = {
    "GNP": {
        "label": "GNP / GNI per Capita",
        "short": "GNP per Capita",
        "unit": "Int'l $ (PPP)",
        "fmt": "${:,.0f}",
        "color": "#2563EB",
        "desc": (
            "Gross National Product / Income per capita (PPP, current international dollars). "
            "Measures the average economic output and purchasing power per person in a country or region."
        ),
    },
    "Population": {
        "label": "Total Population",
        "short": "Population",
        "unit": "People",
        "fmt": "{:,.0f}",
        "color": "#0D9488",
        "desc": (
            "Total midyear population counting all residents regardless of legal status or citizenship."
        ),
    },
    "Edu_prime": {
        "label": "Primary Education Completion (%)",
        "short": "Primary Edu (%)",
        "unit": "%",
        "fmt": "{:.2f}%",
        "color": "#4F46E5",
        "desc": (
            "Primary completion rate (% of relevant age group). Values can occasionally exceed 100% "
            "because of over-age or under-age entrants and grade repetition."
        ),
    },
    "Edu_lower_second": {
        "label": "Lower Secondary Attainment (%)",
        "short": "Lower Sec. Edu (%)",
        "unit": "%",
        "fmt": "{:.2f}%",
        "color": "#7C3AED",
        "desc": (
            "Percentage of the population aged 25+ who have at least completed lower secondary education "
            "(ISCED 2 or higher, cumulative)."
        ),
    },
    "Edu_second": {
        "label": "Upper Secondary Attainment (%)",
        "short": "Upper Sec. Edu (%)",
        "unit": "%",
        "fmt": "{:.2f}%",
        "color": "#D97706",
        "desc": (
            "Percentage of the population aged 25+ who have at least completed upper secondary education "
            "(ISCED 3 or higher, cumulative)."
        ),
    },
    "Edu_post_second": {
        "label": "Post-Secondary Attainment (%)",
        "short": "Post-Sec. Edu (%)",
        "unit": "%",
        "fmt": "{:.2f}%",
        "color": "#059669",
        "desc": (
            "Percentage of the population aged 25+ who have completed post-secondary non-tertiary "
            "education or higher (ISCED 4+, cumulative)."
        ),
    },
    "Unemp": {
        "label": "Unemployment Indicator (%)",
        "short": "Unemp (%)",
        "unit": "%",
        "fmt": "{:.2f}%",
        "color": "#E11D48",
        "desc": (
            "Percentage unemployment-related indicator recorded in the dataset (`Unemp`). "
            "Note: some country-years show elevated values (>30%), reflecting specific subgroup "
            "or World Bank series conventions in the source file."
        ),
    },
}

# Regional, income, and World Bank analytical aggregates (excluded when ranking countries only)
AGGREGATE_ENTITIES = {
    "ARAB WORLD",
    "CARIBBEAN SMALL STATES",
    "CENTRAL EUROPE AND THE BALTICS",
    "EARLY-DEMOGRAPHIC DIVIDEND",
    "EAST ASIA & PACIFIC",
    "EAST ASIA & PACIFIC (EXCLUDING HIGH INCOME)",
    "EAST ASIA & PACIFIC (IDA & IBRD COUNTRIES)",
    "EURO AREA",
    "EUROPE & CENTRAL ASIA",
    "EUROPE & CENTRAL ASIA (EXCLUDING HIGH INCOME)",
    "EUROPE & CENTRAL ASIA (IDA & IBRD COUNTRIES)",
    "EUROPEAN UNION",
    "FRAGILE AND CONFLICT AFFECTED SITUATIONS",
    "HEAVILY INDEBTED POOR COUNTRIES (HIPC)",
    "HIGH INCOME",
    "IBRD ONLY",
    "IDA & IBRD TOTAL",
    "IDA BLEND",
    "IDA ONLY",
    "IDA TOTAL",
    "LATE-DEMOGRAPHIC DIVIDEND",
    "LATIN AMERICA & CARIBBEAN",
    "LATIN AMERICA & CARIBBEAN (EXCLUDING HIGH INCOME)",
    "LATIN AMERICA & THE CARIBBEAN (IDA & IBRD COUNTRIES)",
    "LEAST DEVELOPED COUNTRIES: UN CLASSIFICATION",
    "LOW & MIDDLE INCOME",
    "LOW INCOME",
    "LOWER MIDDLE INCOME",
    "MIDDLE EAST & NORTH AFRICA",
    "MIDDLE EAST & NORTH AFRICA (EXCLUDING HIGH INCOME)",
    "MIDDLE EAST & NORTH AFRICA (IDA & IBRD COUNTRIES)",
    "MIDDLE INCOME",
    "NORTH AMERICA",
    "NOT CLASSIFIED",
    "OECD MEMBERS",
    "OTHER SMALL STATES",
    "PACIFIC ISLAND SMALL STATES",
    "POST-DEMOGRAPHIC DIVIDEND",
    "PRE-DEMOGRAPHIC DIVIDEND",
    "SMALL STATES",
    "SOUTH ASIA",
    "SOUTH ASIA (IDA & IBRD)",
    "SUB-SAHARAN AFRICA",
    "SUB-SAHARAN AFRICA (EXCLUDING HIGH INCOME)",
    "SUB-SAHARAN AFRICA (IDA & IBRD COUNTRIES)",
    "UPPER MIDDLE INCOME",
    "WORLD",
}

ENTITY_ALIASES: dict[str, str] = {
    "usa": "UNITED STATES",
    "u.s.": "UNITED STATES",
    "u.s.a.": "UNITED STATES",
    "us": "UNITED STATES",
    "america": "UNITED STATES",
    "uk": "UNITED KINGDOM",
    "u.k.": "UNITED KINGDOM",
    "britain": "UNITED KINGDOM",
    "england": "UNITED KINGDOM",
    "russia": "RUSSIAN FEDERATION",
    "south korea": "KOREA, REP.",
    "korea republic": "KOREA, REP.",
    "north korea": "KOREA, DEM. PEOPLE'S REP.",
    "iran": "IRAN, ISLAMIC REP.",
    "egypt": "EGYPT, ARAB REP.",
    "venezuela": "VENEZUELA, RB",
    "yemen": "YEMEN, REP.",
    "syria": "SYRIAN ARAB REPUBLIC",
    "hong kong": "HONG KONG SAR, CHINA",
    "macao": "MACAO SAR, CHINA",
    "macau": "MACAO SAR, CHINA",
    "laos": "LAO PDR",
    "slovakia": "SLOVAK REPUBLIC",
    "kyrgyzstan": "KYRGYZ REPUBLIC",
    "ivory coast": "COTE D'IVOIRE",
    "bahamas": "BAHAMAS, THE",
    "gambia": "GAMBIA, THE",
    "dr congo": "CONGO, DEM. REP.",
    "drc": "CONGO, DEM. REP.",
    "uae": "UNITED ARAB EMIRATES",
    "emirates": "UNITED ARAB EMIRATES",
    "eu": "EUROPEAN UNION",
    "oecd": "OECD MEMBERS",
    "global": "WORLD",
    "earth": "WORLD",
    "swaziland": "ESWATINI",
    "macedonia": "MACEDONIA, FYR",
    "brunei": "BRUNEI DARUSSALAM",
    "cape verde": "CABO VERDE",
}

INDICATOR_SYNONYMS: dict[str, list[str]] = {
    "GNP": ["gnp", "gni", "income", "gdp", "wealth", "economy", "economic", "earning", "per capita", "rich", "richest", "poorest"],
    "Population": ["population", "pop", "people", "citizens", "inhabitants", "residents", "populous", "largest country"],
    "Edu_prime": ["edu_prime", "primary education", "primary completion", "primary school", "primary", "elementary", "basic education"],
    "Edu_lower_second": ["edu_lower_second", "lower secondary", "lower second", "middle school", "junior secondary"],
    "Edu_second": ["edu_second", "upper secondary", "secondary education", "secondary school", "high school", "secondary"],
    "Edu_post_second": ["edu_post_second", "post secondary", "post-secondary", "tertiary", "higher education", "college", "university", "degree"],
    "Unemp": ["unemp", "unemployment", "unemployed", "jobless", "joblessness", "labor"],
}

# Curated knowledge base for TF-IDF educational Q&A
KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "topic": "Dataset Overview",
        "q": "What is this dataset about and where does it come from?",
        "a": (
            "The **`edu.csv`** dataset is a World Bank-style global panel dataset covering **264 entities** "
            "(217 individual countries/territories + 47 regional and income aggregates) across **58 years (1960–2017)**, "
            "totaling **15,312 rows** and **10 columns**. It tracks economic strength (`GNP`), demographics (`Population`), "
            "four levels of education (`Edu_prime`, `Edu_lower_second`, `Edu_second`, `Edu_post_second`), and `Unemp`."
        ),
    },
    {
        "topic": "GNP Definition",
        "q": "What does GNP mean in this dataset?",
        "a": (
            "**`GNP`** represents Gross National Income / Product per capita adjusted for Purchasing Power Parity (PPP) "
            "in current international dollars. It measures average resident income and standard of living, enabling fair "
            "cross-country comparisons."
        ),
    },
    {
        "topic": "Primary Education",
        "q": "What does Edu_prime mean and why can it exceed 100%?",
        "a": (
            "**`Edu_prime`** measures the **Primary Education Completion Rate** (% of the relevant age group). "
            "It can exceed **100%** (e.g., Maldives at ~186% in 2002) because the numerator includes students who are "
            "older or younger than the official graduation age—such as late entrants or grade repeaters—while the denominator "
            "counts only children at the official graduation age."
        ),
    },
    {
        "topic": "Lower Secondary",
        "q": "What is Edu_lower_second lower secondary attainment?",
        "a": (
            "**`Edu_lower_second`** is the cumulative percentage of adults aged **25 and older** who have completed "
            "at least **lower secondary education (ISCED 2)**—roughly equivalent to middle school or junior high."
        ),
    },
    {
        "topic": "Upper Secondary",
        "q": "What is Edu_second upper secondary attainment?",
        "a": (
            "**`Edu_second`** is the cumulative percentage of adults aged **25 and older** who have completed "
            "at least **upper secondary education (ISCED 3)**—typically equivalent to high school graduation."
        ),
    },
    {
        "topic": "Post-Secondary",
        "q": "What is Edu_post_second post-secondary tertiary higher education?",
        "a": (
            "**`Edu_post_second`** is the cumulative percentage of adults aged **25 and older** who have completed "
            "**post-secondary non-tertiary education or higher (ISCED 4+)**, including diplomas, bachelor's, and graduate degrees."
        ),
    },
    {
        "topic": "Unemployment",
        "q": "What does Unemp mean in the education dataset?",
        "a": (
            "**`Unemp`** stores a percentage unemployment-related indicator from the source table. "
            "Because it is sparsely reported (~89% missing) and has high values in certain country-years, "
            "always examine sample size and year coverage before drawing broad conclusions."
        ),
    },
    {
        "topic": "Country Codes",
        "q": "What is c_codes and why do some rows have blank c_codes?",
        "a": (
            "**`c_codes`** holds 3-letter **ISO-3 country codes** (e.g., `IND` for India, `USA` for United States). "
            "Regional aggregates (like `WORLD`, `SOUTH ASIA`, `HIGH INCOME`) and a subset of territories/renamed economies "
            "(like `EGYPT, ARAB REP.` or `VIETNAM`) have blank `c_codes` in this CSV. EduBot classifies aggregates explicitly "
            "so country rankings aren't distorted by `WORLD` or `HIGH INCOME`."
        ),
    },
    {
        "topic": "Missing Data",
        "q": "Why are there so many missing values and how should I study or handle them?",
        "a": (
            "International education attainment surveys (especially census-based metrics like `Edu_second`, `Edu_post_second`, "
            "and `Edu_lower_second`) are collected only every 5–10 years in many countries, causing **~89%–95% missingness**. "
            "**Best practices:** (1) Never blindly fill missing education rates with 0; (2) report exact observation count `n` and year; "
            "(3) use nearest-year lookup or linear interpolation carefully for visualizations; (4) filter to complete cases for ML models."
        ),
    },
    {
        "topic": "Correlation vs Causation",
        "q": "Does high correlation between education and GNP prove causation?",
        "a": (
            "**No — correlation does not imply causation!** While education attainment and GNP per capita are strongly "
            "positively correlated, the relationship is bidirectional: richer nations can invest more in schools, and better-educated "
            "workforces boost productivity and economic growth. Confounding variables like governance, health, and infrastructure also play major roles."
        ),
    },
    {
        "topic": "CAGR",
        "q": "What is CAGR compound annual growth rate formula?",
        "a": (
            "**CAGR (Compound Annual Growth Rate)** measures the smoothed annual growth rate between a start value and end value:\n\n"
            "`CAGR = ((End Value / Start Value) ^ (1 / Number of Years)) - 1`\n\n"
            "It is ideal for comparing long-term growth in GNP or Population across different time spans."
        ),
    },
    {
        "topic": "Linear Regression",
        "q": "How does forecasting and linear regression work in this app?",
        "a": (
            "In the **ML Insights & Forecasting** page, the app fits **Linear Regression**, **Polynomial Regression (degree 2)**, "
            "or **Ridge Regression** on a country's historical observations using `scikit-learn`. It holds out the most recent portion "
            "of points (when enough exist) to compute **R²**, **MAE**, and **RMSE**, then projects future values with a ±1 residual "
            "standard deviation uncertainty band."
        ),
    },
    {
        "topic": "K-Means Clustering",
        "q": "How does K-Means clustering group countries?",
        "a": (
            "**K-Means clustering** is an unsupervised machine learning algorithm that groups countries with similar socioeconomic "
            "profiles (standardized GNP per capita and Primary Completion Rate, plus optional extra indicators) into *k* clusters "
            "by minimizing within-cluster variance. Standardizing features via `StandardScaler` ensures Population or GNP scale "
            "doesn't dominate percentage education rates."
        ),
    },
    {
        "topic": "R-Squared",
        "q": "What is R2 R-squared MAE RMSE model evaluation metrics?",
        "a": (
            "- **R² (Coefficient of Determination):** Proportion of variance explained by the model (1.0 = perfect fit, 0.0 = mean baseline).\n"
            "- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted values (same unit as target).\n"
            "- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily than MAE."
        ),
    },
    {
        "topic": "Study Tips",
        "q": "How can I study effectively using this AI Study Assistant?",
        "a": (
            "**Recommended Study Workflow:**\n"
            "1. Ask the **AI Chatbot** targeted questions to build intuition (e.g., compare two nations or ask for top-10 rankings).\n"
            "2. Open **Analytics Dashboard** to visually verify trends and check correlations.\n"
            "3. Use **Flashcards** for active recall of definitions and global benchmarks.\n"
            "4. Take the **Auto-Generated Quiz** to test retention and review explanations.\n"
            "5. Download the **Study Notes** cheat-sheet for quick offline revision."
        ),
    },
    {
        "topic": "Active Recall",
        "q": "What is active recall and spaced repetition?",
        "a": (
            "**Active recall** strengthens memory by retrieving answers from your brain (e.g., flashcards and quizzes) rather than "
            "passively re-reading notes. **Spaced repetition** schedules reviews at increasing intervals—together, they are among "
            "the most effective evidence-based study strategies."
        ),
    },
    {
        "topic": "UNESCO ISCED",
        "q": "What are ISCED education levels?",
        "a": (
            "**ISCED (International Standard Classification of Education)** by UNESCO standardizes education levels worldwide:\n"
            "- **ISCED 1:** Primary education (`Edu_prime`)\n"
            "- **ISCED 2:** Lower secondary (`Edu_lower_second`)\n"
            "- **ISCED 3:** Upper secondary (`Edu_second`)\n"
            "- **ISCED 4+:** Post-secondary / tertiary (`Edu_post_second`)"
        ),
    },
    {
        "topic": "Regional Aggregates",
        "q": "What are the income groups like High Income Low Income Middle Income?",
        "a": (
            "The World Bank classifies economies into **Low Income**, **Lower Middle Income**, **Upper Middle Income**, and "
            "**High Income** based on GNI per capita thresholds. Comparing a country against its income group or region "
            "(like `SOUTH ASIA` or `SUB-SAHARAN AFRICA`) gives much better context than raw global rankings alone."
        ),
    },
    {
        "topic": "Data Normalization",
        "q": "Why use log scale for GNP and Population charts?",
        "a": (
            "`GNP` (from ~\\$230 to ~\\$128,000) and `Population` (from ~4,000 to >1.3 billion) are heavily **right-skewed**. "
            "A **logarithmic scale** spreads out smaller values and compresses extreme outliers, making relationships and growth "
            "rates much easier to see."
        ),
    },
    {
        "topic": "Panel Data",
        "q": "What is panel data or longitudinal data?",
        "a": (
            "**Panel (longitudinal) data** tracks the same entities (here, 264 countries/regions) across multiple time periods "
            "(1960–2017). It lets us analyze both **cross-sectional differences** (comparing countries in one year) and "
            "**time-series trends** (how one country evolved over decades)."
        ),
    },
    {
        "topic": "Data Cleaning",
        "q": "What preprocessing steps were applied to edu.csv?",
        "a": (
            "Key preprocessing in `app.py`:\n"
            "1. Robust UTF-8 loading with encoding repair (fixing `KOREA, DEM. PEOPLE'S REP.`).\n"
            "2. Explicit numeric coercion for `date` and all 7 indicator columns.\n"
            "3. Classification of `entity_type` (`Country` vs `Aggregate / Region`) so rankings stay accurate.\n"
            "4. Cached loading via `@st.cache_data` for fast interactive responsiveness."
        ),
    },
    {
        "topic": "Outliers",
        "q": "What are notable outliers in the dataset?",
        "a": (
            "Examples of notable outliers in `edu.csv`:\n"
            "- **GNP:** Qatar (~\\$128,060 in 2017) is far above the dataset median (~\\$6,720).\n"
            "- **Edu_prime:** Some countries exceed 100% (e.g., Maldives 186.05% in 2002) due to age-group reporting effects.\n"
            "- **Unemp:** Kyrgyz Republic (2005) shows 65.09% — far above typical median (~5.18%)."
        ),
    },
]


# ---------------------------------------------------------------------------
# Data Loading & Caching
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path: str = DATA_FILE) -> pd.DataFrame:
    """Load, clean, and enrich edu.csv for fast analytics and chatbot queries."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    df.columns = [c.strip() for c in df.columns]

    # Clean corrupted apostrophe in Korea, Dem. People's Rep.
    df["country"] = (
        df["country"]
        .astype(str)
        .str.strip()
        .str.replace(r"PEOPLE\W+S REP\.", "PEOPLE'S REP.", regex=True)
    )

    df["date"] = pd.to_numeric(df["date"], errors="coerce").astype("Int64")
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["c_codes"] = df["c_codes"].fillna("").astype(str).str.strip()
    df["entity_type"] = np.where(
        df["country"].isin(AGGREGATE_ENTITIES), "Aggregate / Region", "Country"
    )
    df["display_name"] = df["country"].str.title()

    df = df.sort_values(["country", "date"]).reset_index(drop=True)
    return df


@st.cache_resource(show_spinner=False)
def build_kb_index() -> tuple[TfidfVectorizer, Any]:
    """Build TF-IDF search index over the curated educational knowledge base."""
    corpus = [f"{item['topic']} {item['q']} {item['a']}" for item in KNOWLEDGE_BASE]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    return vectorizer, matrix


# ---------------------------------------------------------------------------
# Helper Formatting Utilities
# ---------------------------------------------------------------------------
def fmt_value(col: str, val: float | None) -> str:
    """Format an indicator value cleanly for display."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    if col == "Population":
        if abs(val) >= 1e9:
            return f"{val / 1e9:.2f}B"
        if abs(val) >= 1e6:
            return f"{val / 1e6:.2f}M"
        if abs(val) >= 1e3:
            return f"{val / 1e3:.1f}K"
        return f"{val:,.0f}"
    if col == "GNP":
        return f"${val:,.0f}"
    return f"{val:.2f}%"


def title_entity(name: str) -> str:
    """Convert uppercase entity string to readable name."""
    replacements = {
        "Oecd": "OECD",
        "Ida": "IDA",
        "Ibrd": "IBRD",
        "Hipc": "HIPC",
        "Sar": "SAR",
        "Pdr": "PDR",
        "Fyr": "FYR",
        "Rb": "RB",
        "Sts.": "Sts.",
        "U.S.": "U.S.",
    }
    text = name.title()
    for k, v in replacements.items():
        text = re.sub(rf"\b{re.escape(k)}\b", v, text)
    return text


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, note: str, accent: str = "") -> None:
    cls = f"kpi-card {accent}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, title: str = "", height: int = 400) -> go.Figure:
    """Apply consistent crisp theme to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=25, t=52 if title else 28, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
        font=dict(family="sans-serif", color="#1E293B"),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0")
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0")
    return fig


def latest_value_for(df_entity: pd.DataFrame, col: str) -> tuple[int | None, float | None]:
    sub = df_entity.dropna(subset=[col])
    if sub.empty:
        return None, None
    row = sub.sort_values("date").iloc[-1]
    return int(row["date"]), float(row[col])


# ---------------------------------------------------------------------------
# Hybrid Offline AI Chatbot Engine
# ---------------------------------------------------------------------------
def extract_entities(query: str, all_entities: list[str]) -> list[str]:
    """Extract matched country or regional aggregate names from a natural language query."""
    q_low = query.lower()
    # Check if user explicitly mentions alias
    matches: list[tuple[int, int, str]] = []  # (start, -len, canonical)

    for alias, canon in ENTITY_ALIASES.items():
        if canon not in all_entities:
            continue
        pat = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
        for m in re.finditer(pat, q_low):
            matches.append((m.start(), -(m.end() - m.start()), canon))

    # Direct matches against entity names (longest first avoids partial overshadowing)
    sorted_entities = sorted(all_entities, key=len, reverse=True)
    for ent in sorted_entities:
        if ent == "NOT CLASSIFIED":
            continue
        ent_low = ent.lower()
        # Avoid matching tiny words accidentally unless exact
        if len(ent_low) < 4:
            continue
        # Match full name or comma-free prefix like "congo"
        pat = rf"(?<![a-z0-9]){re.escape(ent_low)}(?![a-z0-9])"
        m = re.search(pat, q_low)
        if m:
            matches.append((m.start(), -len(ent_low), ent))

    # Deduplicate overlapping spans, preserving left-to-right order in query
    matches.sort(key=lambda x: (x[0], x[1]))
    chosen: list[str] = []
    occupied: list[tuple[int, int]] = []
    for start, neg_len, ent in matches:
        end = start + (-neg_len)
        if any(not (end <= s or start >= e) for s, e in occupied):
            continue
        if ent not in chosen:
            chosen.append(ent)
            occupied.append((start, end))
    return chosen


def extract_indicators(query: str) -> list[str]:
    """Detect indicator columns referenced in the query."""
    q_low = query.lower()
    found: list[tuple[int, str]] = []
    for col, syns in INDICATOR_SYNONYMS.items():
        best_pos = None
        for s in sorted(syns, key=len, reverse=True):
            pat = rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])"
            m = re.search(pat, q_low)
            if m:
                if best_pos is None or m.start() < best_pos:
                    best_pos = m.start()
        if best_pos is not None:
            found.append((best_pos, col))
    found.sort(key=lambda x: x[0])
    # If both lower/upper secondary detected with exact phrase, avoid spurious generic "secondary" match
    cols = [c for _, c in found]
    if "Edu_lower_second" in cols and "Edu_second" in cols:
        if "upper" not in q_low and "edu_second" not in q_low:
            cols.remove("Edu_second")
    if "Edu_post_second" in cols and "Edu_second" in cols:
        if "upper" not in q_low and "high school" not in q_low and "edu_second" not in q_low:
            cols.remove("Edu_second")
    return cols


def extract_years(query: str, min_y: int = 1960, max_y: int = 2017) -> tuple[int | None, int | None, list[int]]:
    """Extract year or year range (1960–2017) from text."""
    yrs = [int(y) for y in re.findall(r"\b(19[6-9]\d|20[0-1]\d)\b", query)]
    yrs = [y for y in yrs if min_y <= y <= max_y]
    if len(yrs) >= 2:
        return min(yrs), max(yrs), yrs
    if len(yrs) == 1:
        return yrs[0], yrs[0], yrs
    return None, None, []


def extract_top_n(query: str, default: int = 10) -> int:
    m = re.search(r"\b(?:top|bottom|lowest|highest|best|worst)\s+(\d{1,2})\b", query.lower())
    if m:
        return max(3, min(20, int(m.group(1))))
    return default


def answer_chatbot_query(query: str, df: pd.DataFrame) -> dict[str, Any]:
    """
    Route a user's natural language question to the appropriate analytical handler
    or TF-IDF educational knowledge base. Returns dict with keys:
      - text: Markdown string
      - fig: optional Plotly Figure
      - table: optional DataFrame
      - tag: intent badge label
    """
    q_clean = query.strip()
    q_low = q_clean.lower()
    all_entities = sorted(df["country"].unique().tolist())

    # 1. Greetings / Help
    if re.fullmatch(r"(hi|hello|hey|good morning|good afternoon|good evening|namaste|help|what can you do)[!.\s?]*", q_low):
        return {
            "tag": "Assistant Guide",
            "text": (
                "Hello! I'm **EduBot AI**, your interactive study assistant powered by the `edu.csv` dataset "
                "(264 countries/regions, **1960–2017**).\n\n"
                "Try asking me:\n"
                "- **Country Profile:** *\"Show India's latest education and GNP profile\"*\n"
                "- **Compare Entities:** *\"Compare India and China GNP from 2000 to 2017\"*\n"
                "- **Rankings:** *\"Top 10 countries by Primary Education in 2015\"*\n"
                "- **Trends & Growth:** *\"How did South Asia primary education change from 1990 to 2016?\"*\n"
                "- **Correlations:** *\"How does GNP correlate with Primary Education?\"*\n"
                "- **Study Concepts:** *\"Why can Edu_prime exceed 100%?\"* or *\"Explain CAGR\"*\n"
                "- **Data Quality:** *\"Which columns have the most missing values?\"*"
            ),
            "fig": None,
            "table": None,
        }

    entities = extract_entities(q_clean, all_entities)
    indicators = extract_indicators(q_clean)
    y_start, y_end, yrs = extract_years(q_clean)

    # 2. Missing data / dataset summary queries
    if any(kw in q_low for kw in ["missing", "null", "nan", "empty", "data quality", "completeness"]):
        miss = (df[NUMERIC_COLS + ["c_codes"]].isna().mean() * 100).round(2)
        summary_df = pd.DataFrame(
            {
                "Column": miss.index,
                "Missing (%)": miss.values,
                "Non-Null Rows": [int(df[c].notna().sum()) for c in miss.index],
            }
        ).sort_values("Missing (%)", ascending=False)
        fig = px.bar(
            summary_df,
            x="Missing (%)",
            y="Column",
            orientation="h",
            color="Missing (%)",
            color_continuous_scale="Tealrose",
            text_auto=".1f",
        )
        fig.update_layout(coloraxis_showscale=False)
        style_plotly_fig(fig, "Missing Value Percentage by Column", height=320)
        return {
            "tag": "Data Quality",
            "text": (
                f"Across **{len(df):,} rows** in `edu.csv`, education attainment columns (`Edu_post_second`, "
                "`Edu_second`, `Edu_lower_second`) have the highest missingness (**~93%–95%**) because national "
                "attainment surveys occur infrequently. `Population` is the most complete (**only 1.08% missing**)."
            ),
            "fig": fig,
            "table": summary_df,
        }

    if (
        any(kw in q_low for kw in ["dataset summary", "overview of dataset", "how many rows", "how many countries", "describe dataset"])
        and not entities
    ):
        n_countries = df[df["entity_type"] == "Country"]["country"].nunique()
        n_agg = df[df["entity_type"] == "Aggregate / Region"]["country"].nunique()
        return {
            "tag": "Dataset Summary",
            "text": (
                f"**Dataset Overview (`edu.csv`)**\n"
                f"- **Total Rows:** `{len(df):,}`\n"
                f"- **Columns:** `{len(df.columns)}` ({', '.join(f'`{c}`' for c in df.columns)})\n"
                f"- **Countries / Territories:** `{n_countries}`\n"
                f"- **Regional / Income Aggregates:** `{n_agg}`\n"
                f"- **Time Span:** `{int(df['date'].min())} – {int(df['date'].max())}` (`{df['date'].nunique()}` years)"
            ),
            "fig": None,
            "table": None,
        }

    # 3. Correlation / relationship queries
    if any(kw in q_low for kw in ["correlat", "relationship", "impact of", "affect", "link between", "versus", " vs "]) and len(entities) == 0:
        if len(indicators) >= 2:
            x_col, y_col = indicators[0], indicators[1]
        elif len(indicators) == 1:
            x_col = "GNP" if indicators[0] != "GNP" else "Edu_prime"
            y_col = indicators[0]
        else:
            x_col, y_col = "GNP", "Edu_prime"

        sub = df[df["entity_type"] == "Country"].dropna(subset=[x_col, y_col]).copy()
        if y_start is not None:
            sub = sub[(sub["date"] >= y_start) & (sub["date"] <= y_end)]
        if len(sub) < 5:
            return {
                "tag": "Correlation",
                "text": f"Not enough overlapping observations between `{x_col}` and `{y_col}` for that filter.",
                "fig": None,
                "table": None,
            }
        r = float(sub[x_col].corr(sub[y_col]))
        strength = (
            "very strong" if abs(r) >= 0.75 else "strong" if abs(r) >= 0.55 else "moderate" if abs(r) >= 0.3 else "weak"
        )
        direction = "positive" if r >= 0 else "negative"
        sample_df = sub.sample(min(1200, len(sub)), random_state=42) if len(sub) > 1200 else sub
        fig = px.scatter(
            sample_df,
            x=x_col,
            y=y_col,
            hover_name="display_name",
            hover_data=["date"],
            opacity=0.65,
            color_discrete_sequence=["#2563EB"],
            labels={x_col: INDICATOR_META[x_col]["label"], y_col: INDICATOR_META[y_col]["label"]},
        )
        if x_col in ("GNP", "Population"):
            fig.update_xaxes(type="log")
        style_plotly_fig(
            fig,
            f"{INDICATOR_META[x_col]['short']} vs {INDICATOR_META[y_col]['short']} (r = {r:.3f})",
            height=350,
        )
        return {
            "tag": "Correlation Analysis",
            "text": (
                f"Across **{len(sub):,} country-year observations**, `{INDICATOR_META[x_col]['short']}` and "
                f"`{INDICATOR_META[y_col]['short']}` have a **{strength} {direction} correlation**:\n\n"
                f"- **Pearson r:** `{r:.3f}`\n"
                f"- **R² (shared variance):** `{r**2:.3f}` ({r**2*100:.1f}%)\n"
                f"- *Reminder:* Correlation shows statistical association, **not causation**."
            ),
            "fig": fig,
            "table": None,
        }

    # 4. Ranking queries (Top / Bottom / Highest / Lowest)
    is_ranking = any(
        kw in q_low
        for kw in ["top ", "bottom ", "highest", "lowest", "best ", "worst ", "largest", "smallest", "richest", "poorest", "rank", "leading"]
    )
    if is_ranking and len(entities) <= 1:
        col = indicators[0] if indicators else (
            "Population" if any(k in q_low for k in ["largest", "populous", "smallest"]) else
            "GNP" if any(k in q_low for k in ["richest", "poorest", "wealth"]) else
            "Edu_prime"
        )
        ascending = any(kw in q_low for kw in ["bottom", "lowest", "worst", "smallest", "poorest"])
        top_n = extract_top_n(q_clean, default=10)
        include_agg = any(kw in q_low for kw in ["region", "aggregate", "income group", "include world"])

        base = df if include_agg else df[df["entity_type"] == "Country"]
        base = base.dropna(subset=[col])

        if y_start is not None:
            yr_df = base[base["date"] == y_start]
            if yr_df.empty:
                # pick closest available year
                avail_years = sorted(base["date"].dropna().unique().tolist())
                chosen_year = min(avail_years, key=lambda y: abs(y - y_start))
                yr_df = base[base["date"] == chosen_year]
                note = f"*(No data for `{y_start}`; showing closest available year **`{int(chosen_year)}`**.)*"
            else:
                chosen_year = y_start
                note = ""
            ranked = yr_df.sort_values(col, ascending=ascending).head(top_n).copy()
        else:
            # Use each country's latest available observation
            ranked = (
                base.sort_values("date")
                .groupby("country", as_index=False)
                .last()
                .sort_values(col, ascending=ascending)
                .head(top_n)
                .copy()
            )
            chosen_year = "Latest Available"
            note = "*(Using each entity's most recent recorded observation.)*"

        dir_label = "Lowest" if ascending else "Top"
        ranked["Display"] = ranked["country"].apply(title_entity)
        ranked["Formatted"] = ranked[col].apply(lambda v: fmt_value(col, v))

        fig = px.bar(
            ranked.sort_values(col, ascending=not ascending),
            x=col,
            y="Display",
            orientation="h",
            color=col,
            color_continuous_scale="Blues" if not ascending else "Sunset",
            hover_data=["date"],
            labels={col: INDICATOR_META[col]["label"], "Display": ""},
        )
        fig.update_layout(coloraxis_showscale=False)
        style_plotly_fig(fig, f"{dir_label} {len(ranked)} — {INDICATOR_META[col]['short']} ({chosen_year})", height=360)

        out_tbl = ranked[["Display", "date", "Formatted"]].rename(
            columns={"Display": "Entity", "date": "Year", "Formatted": INDICATOR_META[col]["short"]}
        ).reset_index(drop=True)
        out_tbl.index = out_tbl.index + 1

        top_row = ranked.iloc[0]
        return {
            "tag": f"{dir_label} {len(ranked)} Ranking",
            "text": (
                f"Here are the **{dir_label} {len(ranked)} {'entities' if include_agg else 'countries'}** for "
                f"**{INDICATOR_META[col]['label']}** ({chosen_year}). {note}\n\n"
                f"#1: **{title_entity(top_row['country'])}** with **{fmt_value(col, float(top_row[col]))}** "
                f"(year `{int(top_row['date'])}`)."
            ),
            "fig": fig,
            "table": out_tbl,
        }

    # 5. Compare two or more entities
    if len(entities) >= 2:
        col = indicators[0] if indicators else "GNP"
        sub = df[df["country"].isin(entities)].dropna(subset=[col]).copy()
        if y_start is not None:
            sub = sub[(sub["date"] >= y_start) & (sub["date"] <= y_end)]
        if sub.empty:
            return {
                "tag": "Comparison",
                "text": (
                    f"No `{INDICATOR_META[col]['label']}` observations were found for "
                    f"**{', '.join(title_entity(e) for e in entities)}** in the requested range. "
                    "Try another indicator (like `GNP`, `Population`, or `Edu_prime`) or wider year range."
                ),
                "fig": None,
                "table": None,
            }
        sub["Entity"] = sub["country"].apply(title_entity)
        fig = px.line(
            sub,
            x="date",
            y=col,
            color="Entity",
            markers=len(sub) < 80,
            labels={"date": "Year", col: INDICATOR_META[col]["label"]},
        )
        style_plotly_fig(fig, f"Comparison: {INDICATOR_META[col]['short']}", height=350)

        rows = []
        for ent in entities:
            es = sub[sub["country"] == ent].sort_values("date")
            if es.empty:
                continue
            first_r, last_r = es.iloc[0], es.iloc[-1]
            diff = float(last_r[col] - first_r[col])
            pct = (diff / first_r[col] * 100) if first_r[col] and first_r[col] != 0 else np.nan
            rows.append(
                {
                    "Entity": title_entity(ent),
                    "Start Year": int(first_r["date"]),
                    "Start Value": fmt_value(col, float(first_r[col])),
                    "Latest Year": int(last_r["date"]),
                    "Latest Value": fmt_value(col, float(last_r[col])),
                    "Change (%)": f"{pct:+.1f}%" if not math.isnan(pct) else "N/A",
                }
            )
        comp_tbl = pd.DataFrame(rows)
        leader = sub.sort_values("date").groupby("country").last()[col].idxmax()
        leader_val = float(sub.sort_values("date").groupby("country").last()[col].max())
        return {
            "tag": "Entity Comparison",
            "text": (
                f"Comparing **{', '.join(title_entity(e) for e in entities)}** on **{INDICATOR_META[col]['label']}**.\n\n"
                f"In the latest available observation, **{title_entity(leader)}** leads with "
                f"**{fmt_value(col, leader_val)}**."
            ),
            "fig": fig,
            "table": comp_tbl,
        }

    # 6. Single entity lookup / trend / profile
    if len(entities) == 1:
        ent = entities[0]
        ent_df = df[df["country"] == ent].sort_values("date")
        pretty = title_entity(ent)

        # Specific indicator + trend or range
        if indicators:
            col = indicators[0]
            sub = ent_df.dropna(subset=[col])
            if sub.empty:
                return {
                    "tag": "Entity Lookup",
                    "text": f"`edu.csv` has **no recorded values** for **{INDICATOR_META[col]['label']}** in **{pretty}**.",
                    "fig": None,
                    "table": None,
                }
            # Exact single-year lookup
            if y_start is not None and y_start == y_end and not any(k in q_low for k in ["trend", "change", "growth", "over time", "history"]):
                exact = sub[sub["date"] == y_start]
                if not exact.empty:
                    val = float(exact.iloc[0][col])
                    msg = f"In **{y_start}**, **{pretty}** had **{INDICATOR_META[col]['label']}** = **{fmt_value(col, val)}**."
                else:
                    closest = sub.iloc[(sub["date"] - y_start).abs().argsort()[:1]].iloc[0]
                    msg = (
                        f"**{pretty}** has no recorded `{col}` value for **{y_start}**. "
                        f"Closest available year is **{int(closest['date'])}**: **{fmt_value(col, float(closest[col]))}**."
                    )
            else:
                if y_start is not None:
                    sub_r = sub[(sub["date"] >= y_start) & (sub["date"] <= y_end)]
                    if not sub_r.empty:
                        sub = sub_r
                first_r, last_r = sub.iloc[0], sub.iloc[-1]
                n_yrs = int(last_r["date"] - first_r["date"])
                v0, v1 = float(first_r[col]), float(last_r[col])
                delta = v1 - v0
                pct_str = f"{delta / v0 * 100:+.1f}%" if v0 > 0 else "N/A"
                cagr_str = (
                    f"{((v1 / v0) ** (1 / n_yrs) - 1) * 100:+.2f}% / yr"
                    if n_yrs > 0 and v0 > 0 and v1 > 0
                    else "N/A"
                )
                msg = (
                    f"**{pretty} — {INDICATOR_META[col]['label']}** ({int(first_r['date'])}–{int(last_r['date'])})\n\n"
                    f"- **First Recorded (`{int(first_r['date'])}`):** {fmt_value(col, v0)}\n"
                    f"- **Latest Recorded (`{int(last_r['date'])}`):** {fmt_value(col, v1)}\n"
                    f"- **Overall Change:** `{pct_str}` | **CAGR:** `{cagr_str}`\n"
                    f"- **Observations:** `{len(sub)}` years (Min: {fmt_value(col, float(sub[col].min()))}, "
                    f"Max: {fmt_value(col, float(sub[col].max()))})"
                )

            fig = px.area(
                sub,
                x="date",
                y=col,
                markers=len(sub) < 40,
                color_discrete_sequence=[INDICATOR_META[col]["color"]],
                labels={"date": "Year", col: INDICATOR_META[col]["label"]},
            )
            style_plotly_fig(fig, f"{pretty}: {INDICATOR_META[col]['short']} Over Time", height=330)
            return {"tag": "Trend Analysis", "text": msg, "fig": fig, "table": None}

        # Full country profile (no specific indicator requested)
        rows = []
        for col in NUMERIC_COLS:
            yr, val = latest_value_for(ent_df, col)
            rows.append(
                {
                    "Indicator": INDICATOR_META[col]["label"],
                    "Latest Year": str(yr) if yr else "—",
                    "Value": fmt_value(col, val),
                    "Coverage (yrs)": int(ent_df[col].notna().sum()),
                }
            )
        prof_tbl = pd.DataFrame(rows)
        code = ent_df["c_codes"].iloc[0] or "Aggregate / Uncoded"
        # Plot primary education or GNP if available
        plot_col = "GNP" if ent_df["GNP"].notna().sum() > 2 else "Population"
        sub_p = ent_df.dropna(subset=[plot_col])
        fig = None
        if not sub_p.empty:
            fig = px.line(
                sub_p,
                x="date",
                y=plot_col,
                color_discrete_sequence=[INDICATOR_META[plot_col]["color"]],
                labels={"date": "Year", plot_col: INDICATOR_META[plot_col]["label"]},
            )
            style_plotly_fig(fig, f"{pretty}: {INDICATOR_META[plot_col]['short']} Trend", height=310)
        return {
            "tag": "Country Profile",
            "text": (
                f"**{pretty}** (`{code}`, *{ent_df['entity_type'].iloc[0]}*) — latest available snapshot "
                f"from `edu.csv`:"
            ),
            "fig": fig,
            "table": prof_tbl,
        }

    # 7. TF-IDF Educational Knowledge Base fallback
    vectorizer, matrix = build_kb_index()
    q_vec = vectorizer.transform([q_clean])
    sims = cosine_similarity(q_vec, matrix).flatten()
    best_idx = int(np.argmax(sims))
    best_score = float(sims[best_idx])

    if best_score >= 0.12:
        entry = KNOWLEDGE_BASE[best_idx]
        return {
            "tag": f"Study Concept • {entry['topic']}",
            "text": entry["a"],
            "fig": None,
            "table": None,
        }

    # 8. If an indicator was mentioned alone without country/ranking, summarize it globally
    if indicators:
        col = indicators[0]
        sub = df[df["entity_type"] == "Country"].dropna(subset=[col])
        latest_med = float(sub[col].median())
        max_r = sub.loc[sub[col].idxmax()]
        min_r = sub.loc[sub[col].idxmin()]
        return {
            "tag": "Indicator Guide",
            "text": (
                f"**{INDICATOR_META[col]['label']} (`{col}`)**\n\n"
                f"{INDICATOR_META[col]['desc']}\n\n"
                f"- **Observations (countries):** `{len(sub):,}`\n"
                f"- **Median:** `{fmt_value(col, latest_med)}`\n"
                f"- **Minimum:** `{fmt_value(col, float(min_r[col]))}` ({title_entity(min_r['country'])}, `{int(min_r['date'])}`)\n"
                f"- **Maximum:** `{fmt_value(col, float(max_r[col]))}` ({title_entity(max_r['country'])}, `{int(max_r['date'])}`)\n\n"
                f"*Tip: Try asking \"Top 10 countries by {col} in 2015\" or \"Compare India and USA {col}\".*"
            ),
            "fig": None,
            "table": None,
        }

    # 9. Polite guidance fallback
    return {
        "tag": "EduBot Suggestion",
        "text": (
            "I couldn't find an exact match for that question yet. Try mentioning a **country** "
            "(e.g., *India, USA, China, Japan, Germany, South Asia*), an **indicator** "
            "(*GNP, Population, Primary Education, Upper/Lower Secondary, Post-Secondary, Unemployment*), "
            "or a **study concept** (*CAGR, missing data, K-Means, correlation, ISCED*)."
        ),
        "fig": None,
        "table": None,
    }


# ---------------------------------------------------------------------------
# Study Tools Generators (Quiz & Flashcards grounded in edu.csv)
# ---------------------------------------------------------------------------
def generate_flashcards(df: pd.DataFrame) -> list[dict[str, str]]:
    """Create a rich deck of flashcards combining real dataset facts and core concepts."""
    countries_df = df[df["entity_type"] == "Country"]
    world_df = df[df["country"] == "WORLD"]
    india_df = df[df["country"] == "INDIA"]

    w_pop_yr, w_pop = latest_value_for(world_df, "Population")
    in_gnp_yr, in_gnp = latest_value_for(india_df, "GNP")
    in_edu_yr, in_edu = latest_value_for(india_df, "Edu_prime")

    q_max_gnp = countries_df.dropna(subset=["GNP"]).loc[countries_df["GNP"].dropna().idxmax()]
    q_max_post = countries_df.dropna(subset=["Edu_post_second"]).loc[
        countries_df["Edu_post_second"].dropna().idxmax()
    ]
    q_max_sec = countries_df.dropna(subset=["Edu_second"]).loc[
        countries_df["Edu_second"].dropna().idxmax()
    ]

    return [
        {
            "category": "Dataset Schema",
            "q": "How many entities and years are covered in edu.csv?",
            "a": "264 entities (217 countries/territories + 47 regional/income aggregates) across 58 years (1960–2017), totaling 15,312 rows.",
        },
        {
            "category": "Indicator",
            "q": "What does GNP measure in this dataset?",
            "a": "Gross National Product / Income per capita (PPP, current international $), reflecting average economic output and purchasing power per resident.",
        },
        {
            "category": "Indicator",
            "q": "Why can Edu_prime (Primary Completion Rate) exceed 100%?",
            "a": "Because over-age and under-age students (e.g., late entrants or grade repeaters) are included in the numerator while the denominator counts only official graduation-age children.",
        },
        {
            "category": "Indicator",
            "q": "What is the difference between Edu_lower_second, Edu_second, and Edu_post_second?",
            "a": "They measure cumulative adult (25+) attainment at ISCED 2 (middle school), ISCED 3 (high school), and ISCED 4+ (post-secondary / college / university).",
        },
        {
            "category": "Global Fact",
            "q": f"What was the World's population in {w_pop_yr} according to edu.csv?",
            "a": f"{fmt_value('Population', w_pop)} ({w_pop:,.0f} people).",
        },
        {
            "category": "Global Fact",
            "q": "Which country achieved the highest GNP per capita in edu.csv?",
            "a": f"{title_entity(q_max_gnp['country'])} with {fmt_value('GNP', float(q_max_gnp['GNP']))} in {int(q_max_gnp['date'])}.",
        },
        {
            "category": "Global Fact",
            "q": "Which country recorded the highest Post-Secondary attainment rate?",
            "a": f"{title_entity(q_max_post['country'])} with {fmt_value('Edu_post_second', float(q_max_post['Edu_post_second']))} in {int(q_max_post['date'])}.",
        },
        {
            "category": "Global Fact",
            "q": "Which country recorded the highest Upper Secondary attainment rate?",
            "a": f"{title_entity(q_max_sec['country'])} with {fmt_value('Edu_second', float(q_max_sec['Edu_second']))} in {int(q_max_sec['date'])}.",
        },
        {
            "category": "Country Fact",
            "q": f"What was India's GNP per capita ({in_gnp_yr}) and Primary Completion Rate ({in_edu_yr})?",
            "a": f"GNP per capita: {fmt_value('GNP', in_gnp)} ({in_gnp_yr}); Primary Education completion: {fmt_value('Edu_prime', in_edu)} ({in_edu_yr}).",
        },
        {
            "category": "Data Science",
            "q": "Why should regional aggregates like WORLD be excluded from country rankings?",
            "a": "Including aggregates mixes multi-billion-person sums/averages with individual countries, distorting Top-N lists and statistical summaries.",
        },
        {
            "category": "Data Science",
            "q": "What is the CAGR formula?",
            "a": "CAGR = (End Value / Start Value)^(1 / Years) - 1. It calculates the smoothed annual compound growth rate over time.",
        },
        {
            "category": "Machine Learning",
            "q": "Why use StandardScaler before K-Means clustering?",
            "a": "K-Means relies on Euclidean distance. Scaling prevents large-magnitude features (like GNP in thousands) from dominating percentage features (0–100%).",
        },
    ]


def generate_quiz_questions(df: pd.DataFrame, topic: str, count: int, seed: int) -> list[dict[str, Any]]:
    """Build dynamic MCQ questions grounded in edu.csv and educational concepts."""
    rng = random.Random(seed)
    cdf = df[df["entity_type"] == "Country"]
    pool: list[dict[str, Any]] = []

    # Concept questions
    concept_qs = [
        {
            "topic": "Indicators & Concepts",
            "q": "Which column in `edu.csv` has the LOWEST percentage of missing values?",
            "options": ["Population", "Edu_post_second", "Edu_second", "Unemp"],
            "answer": "Population",
            "exp": "`Population` is only ~1.1% missing across 1960–2017, whereas secondary/post-secondary attainment columns exceed 93% missing.",
        },
        {
            "topic": "Indicators & Concepts",
            "q": "Why can `Edu_prime` (Primary Completion Rate) exceed 100% for a country?",
            "options": [
                "Over-age/under-age entrants and repeaters are counted in the numerator",
                "It measures total lifetime literacy across all ages",
                "The values are stored in thousands instead of percentages",
                "It adds secondary completion to primary completion",
            ],
            "answer": "Over-age/under-age entrants and repeaters are counted in the numerator",
            "exp": "Official completion ratios divide total graduates/last-grade entrants (all ages) by the population of the official graduation age.",
        },
        {
            "topic": "Indicators & Concepts",
            "q": "Which ISCED level corresponds to `Edu_post_second`?",
            "options": ["ISCED 4+ (Post-secondary / Tertiary)", "ISCED 1 (Primary)", "ISCED 2 (Lower secondary)", "ISCED 0 (Pre-primary)"],
            "answer": "ISCED 4+ (Post-secondary / Tertiary)",
            "exp": "In UNESCO's ISCED framework, Level 4+ covers post-secondary non-tertiary and higher/tertiary education.",
        },
        {
            "topic": "Indicators & Concepts",
            "q": "Why do entries like `WORLD`, `SOUTH ASIA`, and `HIGH INCOME` have blank `c_codes`?",
            "options": [
                "They are regional or income aggregates rather than single countries with ISO-3 codes",
                "They had negative population counts",
                "Their data was deleted in 2017",
                "They only contain text data",
            ],
            "answer": "They are regional or income aggregates rather than single countries with ISO-3 codes",
            "exp": "Only individual sovereign countries/economies carry standard 3-letter ISO-3 codes (`c_codes`).",
        },
        {
            "topic": "Data Science & Analysis",
            "q": "If `GNP` and `Edu_prime` have Pearson r = 0.65, what can we conclude?",
            "options": [
                "A strong positive association exists, though correlation alone does not prove causation",
                "Higher GNP is guaranteed to cause 100% primary education",
                "The two variables are completely unrelated",
                "Primary education causes GNP to drop by 65%",
            ],
            "answer": "A strong positive association exists, though correlation alone does not prove causation",
            "exp": "Correlation quantifies linear association strength and direction; establishing causality requires controlling for confounders.",
        },
        {
            "topic": "Data Science & Analysis",
            "q": "Why is a logarithmic scale often recommended when plotting `Population` or `GNP`?",
            "options": [
                "Both variables are heavily right-skewed across several orders of magnitude",
                "Log scales remove all missing values automatically",
                "Plotly cannot render numbers above 1,000,000",
                "Log scales turn categorical names into numbers",
            ],
            "answer": "Both variables are heavily right-skewed across several orders of magnitude",
            "exp": "GNP ranges from ~$230 to ~$128,060 and Population from ~4K to >1.3B; log scaling makes both small and large economies visible.",
        },
        {
            "topic": "Data Science & Analysis",
            "q": "Which metric measures the proportion of variance explained by a regression model?",
            "options": ["R² (Coefficient of Determination)", "Standard Deviation", "Median", "IQR"],
            "answer": "R² (Coefficient of Determination)",
            "exp": "R² ranges up to 1.0 (perfect prediction); 0.0 means the model performs no better than predicting the mean.",
        },
        {
            "topic": "Data Science & Analysis",
            "q": "Which preprocessing step is essential before applying K-Means clustering on GNP and Edu_prime?",
            "options": [
                "Feature scaling (e.g., StandardScaler)",
                "Replacing missing values with 999999",
                "Sorting country names alphabetically",
                "Converting years to strings",
            ],
            "answer": "Feature scaling (e.g., StandardScaler)",
            "exp": "Without scaling, GNP (hundreds to 100k+) overwhelms Euclidean distance calculations compared to percentages (0–100).",
        },
    ]

    # Dynamic data-grounded questions from edu.csv
    gnp_2017 = cdf[(cdf["date"] == 2017) & (cdf["GNP"].notna())].sort_values("GNP", ascending=False)
    if len(gnp_2017) >= 15:
        top_c = gnp_2017.iloc[0]
        distractors = gnp_2017.iloc[8:30].sample(3, random_state=seed)["country"].apply(title_entity).tolist()
        opts = [title_entity(top_c["country"])] + distractors
        rng.shuffle(opts)
        pool.append(
            {
                "topic": "Global Facts (Dataset)",
                "q": "According to `edu.csv`, which country had the **highest GNP per capita in 2017**?",
                "options": opts,
                "answer": title_entity(top_c["country"]),
                "exp": f"{title_entity(top_c['country'])} led with {fmt_value('GNP', float(top_c['GNP']))} in 2017.",
            }
        )

    post_df = cdf.dropna(subset=["Edu_post_second"]).sort_values("Edu_post_second", ascending=False)
    if len(post_df) >= 20:
        top_p = post_df.iloc[0]
        others = (
            post_df[post_df["country"] != top_p["country"]]
            .drop_duplicates("country")
            .iloc[10:40]
            .sample(3, random_state=seed)["country"]
            .apply(title_entity)
            .tolist()
        )
        opts = [title_entity(top_p["country"])] + others
        rng.shuffle(opts)
        pool.append(
            {
                "topic": "Global Facts (Dataset)",
                "q": "Which country recorded the **highest Post-Secondary attainment rate (`Edu_post_second`)** in `edu.csv`?",
                "options": opts,
                "answer": title_entity(top_p["country"]),
                "exp": f"{title_entity(top_p['country'])} reached {fmt_value('Edu_post_second', float(top_p['Edu_post_second']))} in {int(top_p['date'])}.",
            }
        )

    sec_df = cdf.dropna(subset=["Edu_second"]).sort_values("Edu_second", ascending=False)
    if len(sec_df) >= 20:
        top_s = sec_df.iloc[0]
        others = (
            sec_df[sec_df["country"] != top_s["country"]]
            .drop_duplicates("country")
            .iloc[10:40]
            .sample(3, random_state=seed)["country"]
            .apply(title_entity)
            .tolist()
        )
        opts = [title_entity(top_s["country"])] + others
        rng.shuffle(opts)
        pool.append(
            {
                "topic": "Global Facts (Dataset)",
                "q": "Which country recorded the **highest Upper Secondary attainment rate (`Edu_second`)** in `edu.csv`?",
                "options": opts,
                "answer": title_entity(top_s["country"]),
                "exp": f"{title_entity(top_s['country'])} achieved {fmt_value('Edu_second', float(top_s['Edu_second']))} in {int(top_s['date'])}.",
            }
        )

    # Dynamic single-country value check
    pop_2017 = cdf[(cdf["date"] == 2017) & (cdf["Population"].notna())].sort_values("Population", ascending=False)
    if len(pop_2017) >= 5:
        p1 = pop_2017.iloc[0]
        p2 = pop_2017.iloc[1]
        opts = [title_entity(x) for x in pop_2017.iloc[:4]["country"].tolist()]
        rng.shuffle(opts)
        pool.append(
            {
                "topic": "Global Facts (Dataset)",
                "q": "Which country had the **2nd largest Population in 2017** according to `edu.csv`?",
                "options": opts,
                "answer": title_entity(p2["country"]),
                "exp": f"{title_entity(p1['country'])} was #1 ({fmt_value('Population', float(p1['Population']))}) and {title_entity(p2['country'])} was #2 ({fmt_value('Population', float(p2['Population']))}).",
            }
        )

    # India snapshot question
    in_2017 = cdf[(cdf["country"] == "INDIA") & (cdf["date"] == 2017)]
    if not in_2017.empty and pd.notna(in_2017.iloc[0]["GNP"]):
        val = float(in_2017.iloc[0]["GNP"])
        opts = [f"${val:,.0f}", f"${val * 0.45:,.0f}", f"${val * 2.3:,.0f}", f"${val * 4.1:,.0f}"]
        rng.shuffle(opts)
        pool.append(
            {
                "topic": "Global Facts (Dataset)",
                "q": "What was **India's GNP per capita** in **2017** in `edu.csv`?",
                "options": opts,
                "answer": f"${val:,.0f}",
                "exp": f"In 2017, India's recorded `GNP` per capita (PPP) was ${val:,.0f}.",
            }
        )

    all_pool = pool + concept_qs
    if topic != "All Topics":
        filtered = [q for q in all_pool if q["topic"] == topic]
        if filtered:
            all_pool = filtered
    rng.shuffle(all_pool)
    return all_pool[: min(count, len(all_pool))]


def build_study_notes_markdown(df: pd.DataFrame) -> str:
    """Create a downloadable Markdown cheat-sheet grounded in edu.csv."""
    cdf = df[df["entity_type"] == "Country"]
    lines = [
        "# EduBot AI — Study Cheat Sheet (edu.csv)",
        f"_Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "",
        "## 1. Dataset Snapshot",
        f"- **Rows:** {len(df):,}",
        f"- **Columns:** {len(df.columns)}",
        f"- **Countries / Territories:** {cdf['country'].nunique()}",
        f"- **Regional / Income Aggregates:** {df[df['entity_type'] != 'Country']['country'].nunique()}",
        f"- **Years Covered:** {int(df['date'].min())} – {int(df['date'].max())}",
        "",
        "## 2. Indicator Definitions & Coverage",
    ]
    for col in NUMERIC_COLS:
        non_null = int(df[col].notna().sum())
        miss_pct = df[col].isna().mean() * 100
        med = float(cdf[col].median())
        mx_r = cdf.dropna(subset=[col]).loc[cdf[col].dropna().idxmax()]
        lines.append(
            f"- **`{col}` ({INDICATOR_META[col]['label']}):** {INDICATOR_META[col]['desc']} "
            f"Non-null: `{non_null:,}` ({miss_pct:.1f}% missing) | Median: `{fmt_value(col, med)}` | "
            f"Peak: `{fmt_value(col, float(mx_r[col]))}` ({title_entity(mx_r['country'])}, {int(mx_r['date'])})."
        )
    lines += [
        "",
        "## 3. Key Formulas & Concepts",
        "- **CAGR:** `((End / Start) ^ (1 / Years)) - 1`",
        "- **Pearson r:** Measures linear correlation (-1 to +1). Association ≠ causation.",
        "- **R²:** Variance explained by a regression model (1.0 = ideal).",
        "- **K-Means:** Unsupervised clustering — always apply `StandardScaler` first.",
        "- **Missing Data:** Never replace missing education attainment rates with zero.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def page_chatbot(df: pd.DataFrame) -> None:
    render_hero(
        "AI STUDY ASSISTANT • OFFLINE NLP + TF-IDF ENGINE",
        "EduBot AI — Educational Chatbot",
        "Ask natural-language questions about global education, GNP, population, rankings, "
        "comparisons, correlations, or data science concepts — powered live by edu.csv.",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "tag": "Welcome",
                "content": (
                    "Welcome! I'm **EduBot AI**, your interactive study assistant. "
                    "I run **100% locally** (no API key required!) and analyze all **15,312 rows** "
                    "of `edu.csv` in real time.\n\n"
                    "Click one of the **Quick Study Prompts** below or type any question!"
                ),
                "fig": None,
                "table": None,
            }
        ]

    # Quick Prompt Chips
    st.markdown("**💡 Quick Study Prompts:**")
    quick_prompts = [
        "Show India's latest education and GNP profile",
        "Compare India and China GNP from 2000 to 2017",
        "Top 10 countries by Primary Education in 2015",
        "How does GNP correlate with Primary Education?",
        "Why can Edu_prime exceed 100%?",
        "Which columns have the most missing values?",
    ]
    p_cols = st.columns(3)
    queued_prompt = None
    for idx, prompt in enumerate(quick_prompts):
        with p_cols[idx % 3]:
            if st.button(prompt, key=f"qp_{idx}", width="stretch"):
                queued_prompt = prompt

    # Utility row
    u1, u2, u3 = st.columns([5, 1.5, 1.5])
    with u2:
        transcript = "\n\n".join(
            f"[{m['role'].upper()}] {m['content']}" for m in st.session_state.messages
        )
        st.download_button(
            "📥 Export Chat",
            data=transcript,
            file_name="edubot_chat_transcript.md",
            mime="text/markdown",
            width="stretch",
        )
    with u3:
        if st.button("🗑️ Clear Chat", width="stretch"):
            st.session_state.messages = st.session_state.messages[:1]
            st.rerun()

    st.divider()

    # Render conversation history
    for msg in st.session_state.messages:
        avatar = "🎓" if msg["role"] == "assistant" else "🧑‍💻"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg.get("tag") and msg["role"] == "assistant":
                st.caption(f"🏷️ **{msg['tag']}**")
            st.markdown(msg["content"])
            if msg.get("fig") is not None:
                st.plotly_chart(msg["fig"], width="stretch", key=f"chat_fig_{id(msg)}")
            if msg.get("table") is not None and not msg["table"].empty:
                st.dataframe(msg["table"], width="stretch")

    user_input = st.chat_input("Ask EduBot about countries, indicators, rankings, trends, or study concepts...")
    final_prompt = queued_prompt or user_input

    if final_prompt:
        st.session_state.messages.append({"role": "user", "content": final_prompt, "fig": None, "table": None})
        resp = answer_chatbot_query(final_prompt, df)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "tag": resp["tag"],
                "content": resp["text"],
                "fig": resp["fig"],
                "table": resp["table"],
            }
        )
        st.rerun()


def page_dashboard(df: pd.DataFrame, year_range: tuple[int, int], entity_scope: str) -> None:
    render_hero(
        "INTERACTIVE ANALYTICS • 1960–2017",
        "Global Education & Economic Dashboard",
        "Explore long-term development trends, compare nations side by side, discover top/bottom "
        "global performers, and measure statistical relationships across edu.csv.",
    )

    f_df = df[(df["date"] >= year_range[0]) & (df["date"] <= year_range[1])].copy()
    if entity_scope == "Countries Only":
        f_df = f_df[f_df["entity_type"] == "Country"]
    elif entity_scope == "Regions & Aggregates":
        f_df = f_df[f_df["entity_type"] == "Aggregate / Region"]

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    n_ent = f_df["country"].nunique()
    latest_gnp = f_df["GNP"].dropna()
    latest_edu = f_df["Edu_prime"].dropna()
    w_df = df[(df["country"] == "WORLD") & (df["date"] <= year_range[1])].dropna(subset=["Population"])
    w_pop_str = fmt_value("Population", float(w_df.iloc[-1]["Population"])) if not w_df.empty else "N/A"
    w_yr_str = str(int(w_df.iloc[-1]["date"])) if not w_df.empty else "—"

    with k1:
        render_kpi("Entities in View", f"{n_ent:,}", f"{entity_scope} • {len(f_df):,} rows", "")
    with k2:
        render_kpi(
            "Median GNP / Capita",
            fmt_value("GNP", float(latest_gnp.median())) if not latest_gnp.empty else "N/A",
            f"Range: {year_range[0]}–{year_range[1]}",
            "indigo",
        )
    with k3:
        render_kpi(
            "Avg Primary Completion",
            fmt_value("Edu_prime", float(latest_edu.mean())) if not latest_edu.empty else "N/A",
            f"{len(latest_edu):,} observations",
            "teal",
        )
    with k4:
        render_kpi("World Population", w_pop_str, f"Recorded in {w_yr_str}", "amber")

    st.write("")
    tab1, tab2, tab3 = st.tabs(["📈 Multi-Country Trends", "🏆 Top / Bottom Rankings", "🔬 Correlation Scatter"])

    with tab1:
        c1, c2 = st.columns([2, 1])
        avail_ents = sorted(f_df["country"].unique().tolist())
        defaults = [e for e in ["INDIA", "CHINA", "UNITED STATES", "GERMANY", "BRAZIL"] if e in avail_ents]
        if not defaults and avail_ents:
            defaults = avail_ents[: min(3, len(avail_ents))]
        with c1:
            selected_ents = st.multiselect(
                "Select Countries / Regions to Compare",
                options=avail_ents,
                default=defaults,
                format_func=title_entity,
                max_selections=8,
            )
        with c2:
            ind = st.selectbox(
                "Indicator",
                options=NUMERIC_COLS,
                format_func=lambda c: INDICATOR_META[c]["label"],
                key="dash_trend_ind",
            )

        if selected_ents:
            t_df = f_df[f_df["country"].isin(selected_ents)].dropna(subset=[ind]).copy()
            t_df["Entity"] = t_df["country"].apply(title_entity)
            if t_df.empty:
                st.info(f"No `{INDICATOR_META[ind]['label']}` data recorded for the selected entities in {year_range[0]}–{year_range[1]}.")
            else:
                col_l, col_r = st.columns([1.65, 1])
                with col_l:
                    fig = px.line(
                        t_df,
                        x="date",
                        y=ind,
                        color="Entity",
                        markers=len(t_df) < 100,
                        labels={"date": "Year", ind: INDICATOR_META[ind]["label"]},
                    )
                    style_plotly_fig(fig, f"{INDICATOR_META[ind]['label']} Over Time", height=420)
                    st.plotly_chart(fig, width="stretch")
                with col_r:
                    snap = t_df.sort_values("date").groupby("Entity", as_index=False).last()
                    fig_b = px.bar(
                        snap.sort_values(ind, ascending=True),
                        x=ind,
                        y="Entity",
                        orientation="h",
                        color="Entity",
                        hover_data=["date"],
                        labels={ind: INDICATOR_META[ind]["short"], "Entity": ""},
                    )
                    fig_b.update_layout(showlegend=False)
                    style_plotly_fig(fig_b, "Latest Recorded Snapshot", height=420)
                    st.plotly_chart(fig_b, width="stretch")
        else:
            st.warning("Select at least one country or region to display trends.")

    with tab2:
        r1, r2, r3, r4 = st.columns([1.5, 1, 1, 1])
        with r1:
            r_ind = st.selectbox(
                "Ranking Indicator",
                options=NUMERIC_COLS,
                format_func=lambda c: INDICATOR_META[c]["label"],
                key="rank_ind",
            )
        valid_years = sorted(f_df.dropna(subset=[r_ind])["date"].dropna().astype(int).unique().tolist())
        with r2:
            r_mode = st.selectbox("Order", ["Top (Highest)", "Bottom (Lowest)"])
        with r3:
            top_n = st.slider("Count", 5, 25, 12)
        with r4:
            if valid_years:
                r_year = st.selectbox("Year", options=["Latest Available"] + list(reversed(valid_years)))
            else:
                r_year = "Latest Available"

        base_r = f_df.dropna(subset=[r_ind]).copy()
        if not base_r.empty:
            if r_year == "Latest Available":
                rk = base_r.sort_values("date").groupby("country", as_index=False).last()
            else:
                rk = base_r[base_r["date"] == int(r_year)]
            asc = r_mode.startswith("Bottom")
            rk = rk.sort_values(r_ind, ascending=asc).head(top_n).copy()
            rk["Entity"] = rk["country"].apply(title_entity)
            fig_rk = px.bar(
                rk.sort_values(r_ind, ascending=not asc),
                x=r_ind,
                y="Entity",
                orientation="h",
                color=r_ind,
                color_continuous_scale="Tealgrn" if not asc else "OrRd",
                hover_data=["date"],
                labels={r_ind: INDICATOR_META[r_ind]["label"], "Entity": ""},
            )
            fig_rk.update_layout(coloraxis_showscale=False)
            style_plotly_fig(fig_rk, f"{r_mode} {len(rk)} — {INDICATOR_META[r_ind]['short']} ({r_year})", height=460)
            st.plotly_chart(fig_rk, width="stretch")
        else:
            st.info("No non-null data available for that combination.")

    with tab3:
        s1, s2, s3, s4 = st.columns([1.4, 1.4, 1, 1])
        with s1:
            x_ind = st.selectbox("X-Axis Indicator", NUMERIC_COLS, index=0, format_func=lambda c: INDICATOR_META[c]["label"])
        with s2:
            y_ind = st.selectbox("Y-Axis Indicator", NUMERIC_COLS, index=2, format_func=lambda c: INDICATOR_META[c]["label"])
        with s3:
            log_x = st.checkbox("Log X-axis", value=(x_ind in ("GNP", "Population")))
        with s4:
            show_ols = st.checkbox("Show OLS Trendline", value=True)

        sc_df = f_df.dropna(subset=[x_ind, y_ind]).copy()
        if len(sc_df) < 5:
            st.info("Not enough paired observations for scatter analysis.")
        else:
            r_val = float(sc_df[x_ind].corr(sc_df[y_ind]))
            st.markdown(
                f"<div class='info-card'><b>Pearson Correlation (r):</b> <code>{r_val:.3f}</code> &nbsp;|&nbsp; "
                f"<b>R²:</b> <code>{r_val**2:.3f}</code> &nbsp;|&nbsp; "
                f"<b>Sample Size:</b> <code>{len(sc_df):,}</code> observations</div>",
                unsafe_allow_html=True,
            )
            plot_df = sc_df.sample(min(1800, len(sc_df)), random_state=42) if len(sc_df) > 1800 else sc_df
            fig_sc = px.scatter(
                plot_df,
                x=x_ind,
                y=y_ind,
                color="date",
                color_continuous_scale="Viridis",
                hover_name="display_name",
                hover_data=["date"],
                opacity=0.72,
                labels={x_ind: INDICATOR_META[x_ind]["label"], y_ind: INDICATOR_META[y_ind]["label"], "date": "Year"},
            )
            if log_x:
                fig_sc.update_xaxes(type="log")
            if show_ols and x_ind != y_ind:
                xv = np.log10(sc_df[x_ind].clip(lower=1e-6)) if log_x else sc_df[x_ind]
                yv = sc_df[y_ind]
                valid_mask = np.isfinite(xv) & np.isfinite(yv)
                if valid_mask.sum() >= 3:
                    lr = LinearRegression().fit(xv[valid_mask].to_numpy().reshape(-1, 1), yv[valid_mask].to_numpy())
                    xs_line = np.linspace(float(xv[valid_mask].min()), float(xv[valid_mask].max()), 80)
                    ys_line = lr.predict(xs_line.reshape(-1, 1))
                    fig_sc.add_trace(
                        go.Scatter(
                            x=(10**xs_line) if log_x else xs_line,
                            y=ys_line,
                            mode="lines",
                            name="OLS Fit",
                            line=dict(color="#E11D48", width=2.8, dash="dash"),
                        )
                    )
            style_plotly_fig(fig_sc, f"{INDICATOR_META[x_ind]['short']} vs {INDICATOR_META[y_ind]['short']}", height=460)
            st.plotly_chart(fig_sc, width="stretch")


def page_study_tools(df: pd.DataFrame) -> None:
    render_hero(
        "ACTIVE RECALL • GAMIFIED LEARNING",
        "Interactive Study Tools",
        "Test your understanding with auto-generated quizzes grounded in edu.csv, flip through "
        "active-recall flashcards, and download a structured study cheat-sheet.",
    )

    tab_quiz, tab_cards, tab_notes = st.tabs(["📝 Auto-Generated Quiz", "🃏 Flip Flashcards", "📄 Study Cheat-Sheet"])

    with tab_quiz:
        q1, q2, q3 = st.columns([1.8, 1, 1])
        with q1:
            q_topic = st.selectbox(
                "Quiz Topic",
                ["All Topics", "Indicators & Concepts", "Global Facts (Dataset)", "Data Science & Analysis"],
            )
        with q2:
            q_count = st.slider("Questions", 4, 10, 6)
        with q3:
            st.write("")
            if st.button("🔄 New Quiz", width="stretch"):
                st.session_state.quiz_seed = random.randint(1, 99999)
                st.session_state.quiz_submitted = False
                for k in list(st.session_state.keys()):
                    if k.startswith("quiz_ans_"):
                        del st.session_state[k]
                st.rerun()

        if "quiz_seed" not in st.session_state:
            st.session_state.quiz_seed = 42
        if "quiz_submitted" not in st.session_state:
            st.session_state.quiz_submitted = False

        questions = generate_quiz_questions(df, q_topic, q_count, st.session_state.quiz_seed)

        user_answers: dict[int, str | None] = {}
        for idx, item in enumerate(questions):
            st.markdown(f"<div class='quiz-card'><b>Q{idx+1}.</b> <span style='color:#2563EB;font-size:0.8rem;'>[{item['topic']}]</span><br>{item['q']}</div>", unsafe_allow_html=True)
            user_answers[idx] = st.radio(
                f"Select answer for Q{idx+1}",
                options=item["options"],
                index=None,
                key=f"quiz_ans_{st.session_state.quiz_seed}_{idx}",
                label_visibility="collapsed",
            )

        if st.button("✅ Submit Quiz & Check Score", type="primary"):
            st.session_state.quiz_submitted = True

        if st.session_state.quiz_submitted:
            score = 0
            for idx, item in enumerate(questions):
                chosen = user_answers.get(idx)
                if chosen == item["answer"]:
                    score += 1
                    st.success(f"**Q{idx+1} Correct!** {item['exp']}")
                else:
                    st.error(f"**Q{idx+1} Incorrect.** Correct answer: **{item['answer']}**. {item['exp']}")
            pct = score / max(1, len(questions)) * 100
            st.progress(score / max(1, len(questions)))
            render_kpi(
                "Final Quiz Score",
                f"{score} / {len(questions)} ({pct:.0f}%)",
                "Great work! Click 'New Quiz' to practice with fresh questions." if pct >= 70 else "Review the flashcards and try again!",
                "teal" if pct >= 70 else "amber",
            )

    with tab_cards:
        cards = generate_flashcards(df)
        if "fc_idx" not in st.session_state:
            st.session_state.fc_idx = 0
        if "fc_flipped" not in st.session_state:
            st.session_state.fc_flipped = False
        if "fc_known" not in st.session_state:
            st.session_state.fc_known = set()

        known_count = len(st.session_state.fc_known)
        st.progress(known_count / len(cards))
        st.caption(f"Mastered: **{known_count} / {len(cards)}** cards  •  Card **{st.session_state.fc_idx + 1}** of **{len(cards)}**")

        card = cards[st.session_state.fc_idx]
        if not st.session_state.fc_flipped:
            st.markdown(
                f"""
                <div class="flashcard">
                    <div class="flashcard-tag">❓ QUESTION • {card['category']}</div>
                    <div class="flashcard-text">{card['q']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="flashcard answer">
                    <div class="flashcard-tag">✅ ANSWER • {card['category']}</div>
                    <div class="flashcard-text">{card['a']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("⬅️ Previous", width="stretch"):
                st.session_state.fc_idx = (st.session_state.fc_idx - 1) % len(cards)
                st.session_state.fc_flipped = False
                st.rerun()
        with b2:
            if st.button("🔁 Flip Card", type="primary", width="stretch"):
                st.session_state.fc_flipped = not st.session_state.fc_flipped
                st.rerun()
        with b3:
            is_known = st.session_state.fc_idx in st.session_state.fc_known
            if st.button("☑️ Unmark Known" if is_known else "⭐ Mark Mastered", width="stretch"):
                if is_known:
                    st.session_state.fc_known.remove(st.session_state.fc_idx)
                else:
                    st.session_state.fc_known.add(st.session_state.fc_idx)
                st.rerun()
        with b4:
            if st.button("Next ➡️", width="stretch"):
                st.session_state.fc_idx = (st.session_state.fc_idx + 1) % len(cards)
                st.session_state.fc_flipped = False
                st.rerun()

    with tab_notes:
        notes_md = build_study_notes_markdown(df)
        st.download_button(
            "📥 Download Study Cheat-Sheet (.md)",
            data=notes_md,
            file_name="edubot_study_notes.md",
            mime="text/markdown",
            type="primary",
        )
        st.markdown(notes_md)


def page_ml_insights(df: pd.DataFrame) -> None:
    render_hero(
        "MACHINE LEARNING • SCIKIT-LEARN ANALYTICS",
        "ML Insights & Trend Forecasting",
        "Run live time-series regression forecasting, inspect multi-indicator correlation matrices, "
        "and segment countries into socioeconomic clusters with K-Means.",
    )

    tab_fc, tab_corr, tab_cluster = st.tabs(
        ["🔮 Trend Forecasting", "🔥 Correlation Heatmap", "🧩 K-Means Country Clustering"]
    )

    with tab_fc:
        f1, f2, f3, f4 = st.columns([1.4, 1.4, 1.3, 1])
        entities = sorted(df["country"].unique().tolist())
        with f1:
            ent = st.selectbox(
                "Country / Region",
                options=entities,
                index=entities.index("INDIA") if "INDIA" in entities else 0,
                format_func=title_entity,
            )
        with f2:
            ind = st.selectbox("Target Indicator", NUMERIC_COLS, index=0, format_func=lambda c: INDICATOR_META[c]["label"])
        with f3:
            model_name = st.selectbox(
                "Regression Model",
                ["Linear Regression", "Polynomial Regression (Deg 2)", "Ridge Regression"],
            )
        with f4:
            horizon = st.slider("Forecast Years", 2, 15, 8)

        sub = df[df["country"] == ent].dropna(subset=[ind]).sort_values("date")
        if len(sub) < 6:
            st.warning(
                f"**{title_entity(ent)}** only has `{len(sub)}` recorded observation(s) for "
                f"`{INDICATOR_META[ind]['label']}`. Choose an indicator with at least 6 years of history "
                "(e.g., `GNP`, `Population`, or `Edu_prime`)."
            )
        else:
            X = sub["date"].astype(float).to_numpy().reshape(-1, 1)
            y = sub[ind].astype(float).to_numpy()
            # Center X for numerical stability in polynomial fit
            x_mean = float(X.mean())
            Xc = X - x_mean

            split = max(4, int(len(X) * 0.8))
            Xc_tr, Xc_te = Xc[:split], Xc[split:]
            y_tr, y_te = y[:split], y[split:]

            def make_predict(X_train, y_train, X_eval):
                if model_name.startswith("Polynomial"):
                    poly = PolynomialFeatures(degree=2, include_bias=False)
                    lr = LinearRegression().fit(poly.fit_transform(X_train), y_train)
                    return lr.predict(poly.transform(X_eval)), lambda Z: lr.predict(poly.transform(Z))
                elif model_name.startswith("Ridge"):
                    lr = Ridge(alpha=10.0).fit(X_train, y_train)
                    return lr.predict(X_eval), lr.predict
                else:
                    lr = LinearRegression().fit(X_train, y_train)
                    return lr.predict(X_eval), lr.predict

            if len(Xc_te) >= 2:
                y_te_pred, _ = make_predict(Xc_tr, y_tr, Xc_te)
                r2_val = float(r2_score(y_te, y_te_pred))
                mae_val = float(mean_absolute_error(y_te, y_te_pred))
                rmse_val = float(np.sqrt(mean_squared_error(y_te, y_te_pred)))
            else:
                r2_val, mae_val, rmse_val = np.nan, np.nan, np.nan

            y_fit_full, pred_fn = make_predict(Xc, y, Xc)
            resid_std = float(np.std(y - y_fit_full))

            last_yr = int(X[-1, 0])
            fut_yrs = np.arange(last_yr + 1, last_yr + horizon + 1, dtype=float).reshape(-1, 1)
            fut_pred = pred_fn(fut_yrs - x_mean)
            # Clip percentages/population sensibly for visualization notes
            if ind in ("Edu_lower_second", "Edu_second", "Edu_post_second", "Unemp"):
                fut_pred = np.clip(fut_pred, 0.0, 100.0)
            elif ind in ("GNP", "Population", "Edu_prime"):
                fut_pred = np.clip(fut_pred, 0.0, None)

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi("Training Points", f"{len(X)}", f"{int(X[0,0])}–{last_yr}", "")
            with m2:
                render_kpi("Holdout R²", f"{r2_val:.3f}" if not math.isnan(r2_val) else "N/A", "20% recent holdout", "indigo")
            with m3:
                render_kpi("Holdout MAE", fmt_value(ind, mae_val) if not math.isnan(mae_val) else "N/A", "Mean abs. error", "teal")
            with m4:
                render_kpi(f"Forecast ({last_yr + horizon})", fmt_value(ind, float(fut_pred[-1])), f"+{horizon} yrs ahead", "amber")

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=X.flatten(),
                    y=y,
                    mode="markers+lines",
                    name="Historical Actuals",
                    line=dict(color="#2563EB", width=2.4),
                    marker=dict(size=6),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=X.flatten(),
                    y=y_fit_full,
                    mode="lines",
                    name="Model Fit",
                    line=dict(color="#0D9488", width=2, dash="dot"),
                )
            )
            upper = fut_pred + resid_std
            lower = np.clip(fut_pred - resid_std, 0.0, None)
            fig_fc.add_trace(
                go.Scatter(
                    x=np.concatenate([fut_yrs.flatten(), fut_yrs.flatten()[::-1]]),
                    y=np.concatenate([upper, lower[::-1]]),
                    fill="toself",
                    fillcolor="rgba(217, 119, 6, 0.16)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="±1 Residual Std Band",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=fut_yrs.flatten(),
                    y=fut_pred,
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(color="#D97706", width=3, dash="dash"),
                    marker=dict(size=7, symbol="diamond"),
                )
            )
            style_plotly_fig(
                fig_fc,
                f"{title_entity(ent)} — {INDICATOR_META[ind]['short']} Forecast ({model_name})",
                height=440,
            )
            fig_fc.update_yaxes(title=INDICATOR_META[ind]["label"])
            fig_fc.update_xaxes(title="Year")
            st.plotly_chart(fig_fc, width="stretch")

            with st.expander("📋 View Forecast Table"):
                fc_tbl = pd.DataFrame(
                    {
                        "Year": fut_yrs.flatten().astype(int),
                        "Predicted Value": [fmt_value(ind, float(v)) for v in fut_pred],
                        "Lower Bound (-1σ)": [fmt_value(ind, float(v)) for v in lower],
                        "Upper Bound (+1σ)": [fmt_value(ind, float(v)) for v in upper],
                    }
                )
                st.dataframe(fc_tbl, width="stretch", hide_index=True)

    with tab_corr:
        c_scope = st.radio(
            "Correlation Scope",
            ["Countries Only (All Years)", "All Entities (incl. Aggregates)", "Countries Only (2000–2017)"],
            horizontal=True,
        )
        c_df = df.copy()
        if c_scope.startswith("Countries"):
            c_df = c_df[c_df["entity_type"] == "Country"]
        if "2000" in c_scope:
            c_df = c_df[c_df["date"] >= 2000]

        corr_mat = c_df[NUMERIC_COLS].corr().round(2)
        labels = [INDICATOR_META[c]["short"] for c in NUMERIC_COLS]
        corr_mat.index = labels
        corr_mat.columns = labels

        fig_hm = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        style_plotly_fig(fig_hm, f"Pearson Correlation Matrix — {c_scope}", height=480)
        st.plotly_chart(fig_hm, width="stretch")

    with tab_cluster:
        cl1, cl2 = st.columns([1, 2])
        with cl1:
            k = st.slider("Number of Clusters (k)", 2, 6, 4)
        with cl2:
            st.caption(
                "Uses each country's **most recent available** `GNP` (log-scaled) and `Edu_prime`, "
                "standardized with `StandardScaler` and grouped via `KMeans`."
            )

        cdf = df[df["entity_type"] == "Country"].sort_values("date")
        latest_gnp = cdf.dropna(subset=["GNP"]).groupby("country", as_index=False).last()[["country", "GNP", "date"]].rename(columns={"date": "GNP_Year"})
        latest_edu = cdf.dropna(subset=["Edu_prime"]).groupby("country", as_index=False).last()[["country", "Edu_prime", "date"]].rename(columns={"date": "Edu_Year"})
        merged = latest_gnp.merge(latest_edu, on="country", how="inner")
        merged["log_GNP"] = np.log10(merged["GNP"].clip(lower=1))

        scaler = StandardScaler()
        X_cl = scaler.fit_transform(merged[["log_GNP", "Edu_prime"]])
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        merged["Cluster"] = km.fit_predict(X_cl)
        # Order clusters by average GNP ascending for clean Tier labels
        order_map = (
            merged.groupby("Cluster")["GNP"].mean().sort_values().reset_index()["Cluster"].to_dict()
        )
        inv_map = {old: f"Tier {new + 1}" for new, old in order_map.items()}
        merged["Tier"] = merged["Cluster"].map(inv_map)
        merged["Country"] = merged["country"].apply(title_entity)

        fig_cl = px.scatter(
            merged,
            x="GNP",
            y="Edu_prime",
            color="Tier",
            hover_name="Country",
            hover_data=["GNP_Year", "Edu_Year"],
            log_x=True,
            category_orders={"Tier": [f"Tier {i+1}" for i in range(k)]},
            labels={"GNP": "GNP per Capita (log scale, Int'l $)", "Edu_prime": "Primary Education Completion (%)"},
        )
        style_plotly_fig(fig_cl, f"K-Means Country Segmentation (n = {len(merged)} countries)", height=440)
        st.plotly_chart(fig_cl, width="stretch")

        summary_cl = (
            merged.groupby("Tier")
            .agg(
                Countries=("Country", "count"),
                Avg_GNP=("GNP", "mean"),
                Avg_Primary_Edu=("Edu_prime", "mean"),
                Sample_Countries=("Country", lambda s: ", ".join(s.head(4))),
            )
            .reset_index()
        )
        summary_cl["Avg_GNP"] = summary_cl["Avg_GNP"].apply(lambda v: fmt_value("GNP", v))
        summary_cl["Avg_Primary_Edu"] = summary_cl["Avg_Primary_Edu"].apply(lambda v: f"{v:.1f}%")
        st.dataframe(summary_cl, width="stretch", hide_index=True)


def page_explorer(df: pd.DataFrame, year_range: tuple[int, int], entity_scope: str) -> None:
    render_hero(
        "DATA DICTIONARY • QUALITY AUDIT • RAW BROWSER",
        "Dataset Explorer & Guide",
        "Inspect schema definitions, evaluate missing-data patterns across columns and decades, "
        "search the underlying records, and export filtered CSV subsets.",
    )

    tab_dict, tab_qual, tab_raw = st.tabs(["📖 Data Dictionary", "🩺 Data Quality", "🔎 Raw Data Browser"])

    with tab_dict:
        rows = []
        for col in df.columns:
            miss = df[col].isna().mean() * 100
            if col in INDICATOR_META:
                desc = INDICATOR_META[col]["desc"]
                unit = INDICATOR_META[col]["unit"]
            elif col == "country":
                desc = "Country, territory, or World Bank regional/income aggregate name."
                unit = "Text"
            elif col == "date":
                desc = "Calendar year of the observation (1960–2017)."
                unit = "Year"
            elif col == "c_codes":
                desc = "3-letter ISO-3 country code (blank for aggregates and select territories)."
                unit = "ISO-3"
            elif col == "entity_type":
                desc = "Derived classification distinguishing individual Countries from Aggregates."
                unit = "Category"
            else:
                desc = "Formatted readable name for UI display."
                unit = "Text"
            rows.append(
                {
                    "Column": col,
                    "Type": str(df[col].dtype),
                    "Unit": unit,
                    "Non-Null": f"{int(df[col].notna().sum()):,}",
                    "Missing (%)": f"{miss:.2f}%",
                    "Description": desc,
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with tab_qual:
        miss_df = pd.DataFrame(
            {
                "Column": NUMERIC_COLS + ["c_codes"],
                "Missing (%)": [round(df[c].isna().mean() * 100, 2) for c in NUMERIC_COLS + ["c_codes"]],
            }
        ).sort_values("Missing (%)", ascending=True)
        fig_m = px.bar(
            miss_df,
            x="Missing (%)",
            y="Column",
            orientation="h",
            color="Missing (%)",
            color_continuous_scale="Tealrose",
            text_auto=".1f",
        )
        fig_m.update_layout(coloraxis_showscale=False)
        style_plotly_fig(fig_m, "Missingness Percentage by Column", height=350)
        st.plotly_chart(fig_m, width="stretch")

        # Coverage over years
        cov = (
            df[df["entity_type"] == "Country"]
            .groupby("date")[NUMERIC_COLS]
            .apply(lambda g: g.notna().mean() * 100)
            .reset_index()
            .melt(id_vars="date", var_name="Indicator", value_name="Coverage (%)")
        )
        fig_cov = px.line(
            cov,
            x="date",
            y="Coverage (%)",
            color="Indicator",
            labels={"date": "Year", "Coverage (%)": "Non-Null Countries (%)"},
        )
        style_plotly_fig(fig_cov, "Data Availability Over Time (Countries Only)", height=390)
        st.plotly_chart(fig_cov, width="stretch")

    with tab_raw:
        f_df = df[(df["date"] >= year_range[0]) & (df["date"] <= year_range[1])].copy()
        if entity_scope == "Countries Only":
            f_df = f_df[f_df["entity_type"] == "Country"]
        elif entity_scope == "Regions & Aggregates":
            f_df = f_df[f_df["entity_type"] == "Aggregate / Region"]

        search = st.text_input("Search by country name or ISO code", placeholder="e.g., INDIA, USA, SOUTH ASIA, DEU")
        if search.strip():
            s_up = search.strip().upper()
            f_df = f_df[f_df["country"].str.contains(s_up, na=False) | f_df["c_codes"].str.contains(s_up, na=False)]

        drop_empty = st.checkbox("Hide rows where all 7 numeric indicators are empty", value=True)
        if drop_empty:
            f_df = f_df.dropna(subset=NUMERIC_COLS, how="all")

        show_cols = ["country", "c_codes", "entity_type", "date"] + NUMERIC_COLS
        st.caption(f"Showing **{min(500, len(f_df)):,}** of **{len(f_df):,}** matching rows.")
        st.dataframe(f_df[show_cols].head(500), width="stretch", hide_index=True)

        st.download_button(
            "📥 Download Filtered CSV",
            data=f_df[show_cols].to_csv(index=False).encode("utf-8"),
            file_name="edu_filtered.csv",
            mime="text/csv",
            type="primary",
        )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        df = load_dataset()
    except Exception as exc:
        st.error(f"Could not load `edu.csv`: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h3>🎓 EduBot AI</h3>
                <p>Study Assistant &amp; Education Analytics</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            [
                "🤖 AI Study Chatbot",
                "📊 Analytics Dashboard",
                "🎓 Study Tools",
                "🔮 ML Insights & Forecasting",
                "📁 Dataset Explorer",
            ],
            index=0,
        )

        st.divider()
        st.markdown("**Global Filters**")
        min_y, max_y = int(df["date"].min()), int(df["date"].max())
        year_range = st.slider("Year Range", min_y, max_y, (1990, max_y))
        entity_scope = st.selectbox(
            "Entity Scope",
            ["Countries Only", "All Entities", "Regions & Aggregates"],
            index=0,
        )

        st.divider()
        st.caption(
            "**Dataset:** `edu.csv` (1960–2017)  \n"
            f"**Records:** `{len(df):,}` rows  \n"
            "**Countries:** `217` • **Aggregates:** `47`  \n"
            "**AI Engine:** Local NLP + TF-IDF *(Offline)*"
        )

    if page == "🤖 AI Study Chatbot":
        page_chatbot(df)
    elif page == "📊 Analytics Dashboard":
        page_dashboard(df, year_range, entity_scope)
    elif page == "🎓 Study Tools":
        page_study_tools(df)
    elif page == "🔮 ML Insights & Forecasting":
        page_ml_insights(df)
    else:
        page_explorer(df, year_range, entity_scope)


if __name__ == "__main__":
    main()
