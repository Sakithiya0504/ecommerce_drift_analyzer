import os
import uuid
import json
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, redirect, url_for, send_file, session, flash
from sqlalchemy import create_engine, text

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from werkzeug.security import generate_password_hash, check_password_hash

from strategy_library import STRATEGY_LIBRARY
from report_generator import generate_business_report_pdf

def safe_read_csv(path):
    try:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return pd.read_csv(path)
        return pd.DataFrame()
    except Exception:
        return pd.DataFrame()

def is_weak_data(df):
    return (
        df is None or
        df.empty or
        len(df) < 20 or
        df["Customer ID"].nunique() < 5
    )

def safe_numeric_max(series, default=0.0):
    try:
        if series is None:
            return default
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return default
        return float(s.max())
    except Exception:
        return default


def safe_numeric_sum(series, default=0.0):
    try:
        if series is None:
            return default
        s = pd.to_numeric(series, errors="coerce").fillna(0)
        if s.empty:
            return default
        return float(s.sum())
    except Exception:
        return default


def is_effectively_zero(value, tol=1e-9):
    try:
        return abs(float(value or 0)) <= tol
    except Exception:
        return True


def all_pct_changes_zero(df):
    """
    Returns True if drift table has no meaningful % change at all.
    """
    if df is None or df.empty:
        return True

    if "pct_change" not in df.columns:
        return True

    s = pd.to_numeric(df["pct_change"], errors="coerce").fillna(0)
    return bool((s.abs() <= 1e-9).all())

# -------------------------
# Paths / Config
# -------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
DB_PATH = os.path.join(BASE_DIR, "database.db")
DB_URL = f"sqlite:///{DB_PATH}"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

REQUIRED_COLUMNS = {
    "Customer ID",
    "Invoice",
    "InvoiceDate",
    "Quantity",
    "Price",
    "StockCode", 
    "Description",
}

EPS = 1e-9

COST_MULTIPLIER = {
    "low": 1.00,
    "medium": 0.92,
    "high": 0.82
}

RISK_MULTIPLIER = {
    "low": 1.00,
    "medium": 0.90,
    "high": 0.78
}

app = Flask(__name__)
app.secret_key = "super_secret_key"

engine = create_engine(DB_URL, future=True)

# -------------------------
# DB setup
# -------------------------
def init_db():
    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            saved_path TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            columns TEXT NOT NULL,
            uploaded_at TEXT NOT NULL
        );
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """))

init_db()

# -------------------------
# Helper: Login Check
# -------------------------
def is_logged_in():
    return "user_id" in session

# -------------------------
# Data Cleaning
# -------------------------
def clean_dataset(df):
    df = df.dropna(subset=["Customer ID"])
    df = df[df["Quantity"] > 0]
    df = df[df["Price"] > 0]

    if "TotalPrice" in df.columns:
        df = df[df["TotalPrice"] > 0]

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])

    if "Description" in df.columns:
        df["Description"] = df["Description"].astype(str).str.strip()
        df = df[df["Description"] != ""]
        df = df[df["Description"].str.lower() != "nan"]

    return df

def filter_valid_products(df):
    if "Description" not in df.columns:
        return df

    df = df.copy()
    df["Description"] = df["Description"].astype(str).str.strip()

    invalid_patterns = [
        r"\bmanual\b",
        r"\bpostage\b",
        r"\bdiscount\b",
        r"\badjustment\b",
        r"\bbank charges?\b",
        r"\bcarriage\b",
        r"\bamazon fee\b",
        r"\btest\b",
        r"\bsamples?\b"
    ]

    pattern = "|".join(invalid_patterns)
    df = df[~df["Description"].str.lower().str.contains(pattern, regex=True, na=False)]

    return df

# -------------------------
# Customer Summary
# -------------------------
def build_customer_summary(df):
    summary = (
        df.groupby("Customer ID")
        .agg({
            "Invoice": "nunique",
            "TotalPrice": "sum",
            "InvoiceDate": "max"
        })
        .reset_index()
    )

    summary.rename(columns={
        "Invoice": "frequency",
        "TotalPrice": "monetary",
        "InvoiceDate": "last_purchase_date"
    }, inplace=True)

    reference_date = df["InvoiceDate"].max()
    summary["recency"] = (reference_date - summary["last_purchase_date"]).dt.days

    return summary

# -------------------------
# KMeans Segmentation
# -------------------------
def kmeans_segment_customers(summary_df, k=5):
    df = summary_df.copy()

    X = df[["recency", "frequency", "monetary"]].copy()
    X["frequency"] = np.log1p(X["frequency"])
    X["monetary"] = np.log1p(X["monetary"])

    n_samples = len(df)

    if n_samples < 2:
        raise ValueError(f"Not enough customers for clustering. Need at least 2, got {n_samples}.")

    effective_k = min(k, n_samples)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=effective_k, n_init=10, random_state=42)
    df["cluster"] = model.fit_predict(X_scaled)

    cluster_stats = (
        df.groupby("cluster")[["recency", "frequency", "monetary"]]
        .mean()
        .sort_index()
    )

    monetary_top = cluster_stats["monetary"].quantile(0.80)
    freq_top = cluster_stats["frequency"].quantile(0.80)
    recency_top = cluster_stats["recency"].quantile(0.80)

    monetary_low = cluster_stats["monetary"].quantile(0.20)
    freq_low = cluster_stats["frequency"].quantile(0.20)

    cluster_to_label = {}

    for cid, row in cluster_stats.iterrows():
        r, f, m = row["recency"], row["frequency"], row["monetary"]

        if r >= recency_top:
            label = "Inactive / Churn Risk"
        elif m >= monetary_top and f >= freq_top:
            label = "VIP / High Value Loyal"
        elif m >= monetary_top:
            label = "High Spenders"
        elif m <= monetary_low and f <= freq_low:
            label = "Low Value"
        else:
            label = "Regular"

        label = str(label).strip()
        label = label.replace("/", "-")
        cluster_to_label[int(cid)] = label

    df["segment"] = df["cluster"].map(cluster_to_label)

    def explain_segment(segment_name):
        if segment_name == "VIP / High Value Loyal":
            return "Frequent customers with high spending and strong loyalty"
        elif segment_name == "High Spenders":
            return "Customers who spend highly but may not purchase very often"
        elif segment_name == "Inactive / Churn Risk":
            return "Customers who have not purchased recently and may be disengaging"
        elif segment_name == "Low Value":
            return "Customers with low purchase frequency and low spending"
        else:
            return "Customers with moderate purchase behavior and stable activity"

    df["segment_explanation"] = df["segment"].apply(explain_segment)

    return df
# -------------------------
# Elbow Method
# -------------------------
def compute_elbow_inertia(summary_df):
    X = summary_df[["recency", "frequency", "monetary"]].copy()

    X["frequency"] = np.log1p(X["frequency"])
    X["monetary"] = np.log1p(X["monetary"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    inertias = []

    n_samples = len(X_scaled)
    max_k = min(10, n_samples - 1)

    if max_k < 2:
        return pd.DataFrame(columns=["k", "inertia"])

    rows = []
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        rows.append({
            "k": k,
            "inertia": model.inertia_
        })

    return pd.DataFrame(rows)

# -------------------------
# Drift Detection Helpers
# -------------------------
def add_month(df):
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df["month"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    return df

def get_last_two_months(df):
    months = sorted(df["month"].unique())

    if len(months) < 2:
        return None, None

    return months[-2], months[-1]

def fit_kmeans_on_baseline(summary_df, k=5, random_state=42):
    summary_df = summary_df.copy()

    # Keep only rows with valid RFM values
    summary_df = summary_df.dropna(subset=["recency", "frequency", "monetary"])

    n_samples = len(summary_df)

    if n_samples < 2:
        raise ValueError(
            f"Not enough customers for clustering. Need at least 2, got {n_samples}."
        )

    effective_k = min(k, n_samples)

    X = summary_df[["recency", "frequency", "monetary"]].copy()
    X["frequency"] = np.log1p(X["frequency"])
    X["monetary"] = np.log1p(X["monetary"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=effective_k, n_init=10, random_state=random_state)
    clusters = model.fit_predict(X_scaled)

    baseline_segmented = summary_df.copy()
    baseline_segmented["cluster"] = clusters

    cluster_stats = (
        baseline_segmented.groupby("cluster")[["recency", "frequency", "monetary"]]
        .mean()
        .sort_index()
    )

    monetary_top = cluster_stats["monetary"].quantile(0.80)
    freq_top = cluster_stats["frequency"].quantile(0.80)
    recency_top = cluster_stats["recency"].quantile(0.80)
    monetary_low = cluster_stats["monetary"].quantile(0.20)
    freq_low = cluster_stats["frequency"].quantile(0.20)

    cluster_to_label = {}
    for cluster_id, row in cluster_stats.iterrows():
        r, f, m = row["recency"], row["frequency"], row["monetary"]

        if r >= recency_top:
            label = "Inactive / Churn Risk"
        elif (m >= monetary_top) and (f >= freq_top):
            label = "VIP / High Value Loyal"
        elif m >= monetary_top:
            label = "High Spenders"
        elif (m <= monetary_low) and (f <= freq_low):
            label = "Low Value"
        else:
            label = "Regular"

        cluster_to_label[int(cluster_id)] = label

    baseline_segmented["segment"] = baseline_segmented["cluster"].map(cluster_to_label)

    return scaler, model, cluster_to_label, baseline_segmented
def apply_kmeans(summary_df, scaler, model, cluster_to_label):
    X = summary_df[["recency", "frequency", "monetary"]].copy()
    X["frequency"] = np.log1p(X["frequency"])
    X["monetary"] = np.log1p(X["monetary"])

    X_scaled = scaler.transform(X)
    clusters = model.predict(X_scaled)

    seg = summary_df.copy()
    seg["cluster"] = clusters
    seg["segment"] = seg["cluster"].map(cluster_to_label)
    return seg

def segment_distribution(segmented_df):
    counts = segmented_df["segment"].value_counts(dropna=False)
    pct = (counts / counts.sum()) * 100

    out = pd.DataFrame({
        "segment": counts.index,
        "customers": counts.values,
        "pct": pct.values
    })

    return out.sort_values("pct", ascending=False).reset_index(drop=True)

def compare_drift(baseline_seg, current_seg):
    base_dist = segment_distribution(baseline_seg).set_index("segment")
    curr_dist = segment_distribution(current_seg).set_index("segment")

    merged_dist = base_dist.join(
        curr_dist,
        lsuffix="_baseline",
        rsuffix="_current",
        how="outer"
    ).fillna(0)

    merged_dist["pct_change"] = (
        merged_dist["pct_current"] - merged_dist["pct_baseline"]
    )

    base_stats = (
        baseline_seg.groupby("segment")[["recency", "frequency", "monetary"]]
        .mean()
        .add_suffix("_baseline")
    )

    curr_stats = (
        current_seg.groupby("segment")[["recency", "frequency", "monetary"]]
        .mean()
        .add_suffix("_current")
    )

    merged_stats = base_stats.join(curr_stats, how="outer").fillna(0)

    merged_stats["recency_change"] = (
        merged_stats["recency_current"] - merged_stats["recency_baseline"]
    )
    merged_stats["frequency_change"] = (
        merged_stats["frequency_current"] - merged_stats["frequency_baseline"]
    )
    merged_stats["monetary_change"] = (
        merged_stats["monetary_current"] - merged_stats["monetary_baseline"]
    )

    final = merged_dist.join(merged_stats, how="outer").reset_index()

    # ------------------------------
    # NEW: INTERPRETATION LAYER
    # ------------------------------

    def classify_drift(pct):
        if pct > 5:
            return "Growing"
        elif pct < -5:
            return "Declining"
        else:
            return "Stable"

        
    def business_impact(row):
        if row["drift_type"] == "Declining":
            return "Customer engagement is decreasing, potential revenue risk"
        elif row["drift_type"] == "Growing":
            return "Customer segment is expanding, opportunity to maximize value"
        else:
            return "No significant behavioral change"

    def recommended_action(row):
        if row["drift_type"] == "Declining":
            return "Launch retention campaigns and targeted offers"
        elif row["drift_type"] == "Growing":
            return "Upsell and cross-sell strategies to maximize revenue"
        else:
            return "Monitor behavior for future changes"

    final["drift_type"] = final["pct_change"].apply(classify_drift)
    final["primary_cause"] = final.apply(get_primary_behavior_driver, axis=1)
    final["business_impact"] = final.apply(business_impact, axis=1)
    final["recommended_action"] = final.apply(recommended_action, axis=1)

    def explain_segment(seg):
        seg = str(seg).strip()

        if seg == "Inactive / Churn Risk":
            return "Customers are not purchasing recently and may churn"
        elif seg == "VIP / High Value Loyal":
            return "Highly valuable and frequent customers"
        elif seg == "Regular":
            return "Consistent purchasing behavior"
        elif seg == "Low Value":
            return "Low engagement and spending"
        elif seg == "High Spenders":
            return "High monetary contribution but not frequent"
        else:
            return "Unknown segment"

    final["segment_explanation"] = final["segment"].apply(explain_segment)

    drift_score = merged_dist["pct_change"].abs().sum() / 2

    return final, drift_score

def compute_behavioral_drift_timeline(df, k=5):
    """
    Build month-to-month drift timeline using consecutive month pairs.

    Output columns:
    - baseline_month
    - current_month
    - period_label
    - drift_score
    - drift_level
    - top_shift_segment
    - top_shift_value
    - priority_segment
    - priority_score
    - urgency
    - high_drift_alert
    - early_warning
    """
    if df.empty or "month" not in df.columns:
        return pd.DataFrame()

    working_df = df.copy()
    months = sorted(working_df["month"].dropna().unique().tolist())

    if len(months) < 2:
        return pd.DataFrame()

    timeline_rows = []

    for i in range(len(months) - 1):
        base_m = months[i]
        curr_m = months[i + 1]

        base = working_df[working_df["month"] == base_m].copy()
        curr = working_df[working_df["month"] == curr_m].copy()

        if base.empty or curr.empty:
            continue

        base_sum = build_customer_summary(base)
        curr_sum = build_customer_summary(curr)

        if base_sum.empty or curr_sum.empty:
            continue

        if len(base_sum) < 2 or len(curr_sum) < 2:
            continue
        try:
            scaler, model, cluster_to_label, base_seg = fit_kmeans_on_baseline(base_sum, k=k)
            curr_seg = apply_kmeans(curr_sum, scaler, model, cluster_to_label)

            drift_df, drift_score = compare_drift(base_seg, curr_seg)
            priority_df = build_priority_segment_table(drift_df)
        except Exception:
            continue

        if drift_df.empty:
            continue

        if drift_score < 10:
            drift_level = "Low Drift"
        elif drift_score < 25:
            drift_level = "Moderate Drift"
        else:
            drift_level = "High Drift"

        top_shift_segment = "N/A"
        top_shift_value = 0.0

        if "pct_change" in drift_df.columns and "segment" in drift_df.columns:
            top_shift_row = drift_df.iloc[drift_df["pct_change"].abs().idxmax()]
            top_shift_segment = top_shift_row.get("segment", "N/A")
            top_shift_value = float(abs(top_shift_row.get("pct_change", 0) or 0))

        priority_segment = "N/A"
        priority_score = 0.0
        urgency = "Low"

        if not priority_df.empty and "segment" in priority_df.columns:
            top_priority = priority_df.iloc[0]
            priority_segment = top_priority.get("segment", "N/A")
            priority_score = float(top_priority.get("priority_score", 0) or 0)
            urgency = top_priority.get("urgency_label", "Low")

        high_drift_alert = bool(drift_score >= 20)

        timeline_rows.append({
            "baseline_month": base_m,
            "current_month": curr_m,
            "period_label": f"{base_m} → {curr_m}",
            "drift_score": round(float(drift_score), 2),
            "drift_level": drift_level,
            "top_shift_segment": top_shift_segment,
            "top_shift_value": round(top_shift_value, 2),
            "priority_segment": priority_segment,
            "priority_score": round(priority_score, 4),
            "urgency": urgency,
            "high_drift_alert": high_drift_alert,
            "early_warning": False
        })

    timeline_df = pd.DataFrame(timeline_rows)

    if timeline_df.empty:
        return timeline_df

    # --------------------------------------------
    # Drift Early Warning Algorithm
    # Rule:
    # If drift score increases for 3 consecutive periods,
    # mark the current period as an early warning.
    # --------------------------------------------
    timeline_df["early_warning"] = False

    scores = timeline_df["drift_score"].tolist()

    for i in range(2, len(scores)):
        if scores[i] > scores[i - 1] and scores[i - 1] > scores[i - 2]:
            timeline_df.loc[i, "early_warning"] = True

    return timeline_df

from sklearn.linear_model import LinearRegression
import numpy as np

def compute_drift_forecast(timeline_df):
    """
    Predict next-period drift using simple linear regression.
    """

    if timeline_df.empty or len(timeline_df) < 3:
        return {
            "forecast_available": False,
            "predicted_drift": None,
            "forecast_risk": "Insufficient Data"
        }

    # X = time index (0,1,2,...)
    X = np.arange(len(timeline_df)).reshape(-1, 1)

    # y = drift scores
    y = timeline_df["drift_score"].values

    # Train model
    model = LinearRegression()
    model.fit(X, y)

    # Predict next index
    next_index = np.array([[len(timeline_df)]])
    predicted_drift = float(model.predict(next_index)[0])

    # Classify risk
    if predicted_drift < 10:
        risk = "Low Risk"
    elif predicted_drift < 25:
        risk = "Moderate Risk"
    else:
        risk = "High Risk"

    return {
        "forecast_available": True,
        "predicted_drift": round(predicted_drift, 2),
        "forecast_risk": risk
    }

# -------------------------
# Product Preference
# -------------------------
def compute_segment_product_preferences(df_transactions, segmented_customers, top_n=5):
    empty_cols = [
        "segment", "Description",
        "total_quantity", "total_revenue",
        "unique_customers", "avg_unit_price"
    ]

    if "Description" not in df_transactions.columns:
        empty_df = pd.DataFrame(columns=empty_cols)
        return empty_df, empty_df, empty_df

    merged = df_transactions.merge(
        segmented_customers[["Customer ID", "segment"]],
        on="Customer ID",
        how="inner"
    )

    if merged.empty:
        empty_df = pd.DataFrame(columns=empty_cols)
        return empty_df, empty_df, empty_df

    product_pref = (
        merged.groupby(["segment", "StockCode", "Description"])
        .agg(
            total_quantity=("Quantity", "sum"),
            total_revenue=("TotalPrice", "sum"),
            unique_customers=("Customer ID", "nunique")
        )
        .reset_index()
    )

    product_pref["avg_unit_price"] = (
        product_pref["total_revenue"] / product_pref["total_quantity"]
    ).replace([np.inf, -np.inf], 0).fillna(0)

    top_by_volume = (
        product_pref.sort_values(
            ["segment", "total_quantity", "total_revenue"],
            ascending=[True, False, False]
        )
        .groupby("segment")
        .head(top_n)
        .reset_index(drop=True)
    )

    top_by_revenue = (
        product_pref.sort_values(
            ["segment", "total_revenue", "unique_customers"],
            ascending=[True, False, False]
        )
        .groupby("segment")
        .head(top_n)
        .reset_index(drop=True)
    )

    top_by_avg_price = (
        product_pref[product_pref["total_quantity"] >= 5]
        .sort_values(
            ["segment", "avg_unit_price", "total_revenue"],
            ascending=[True, False, False]
        )
        .groupby("segment")
        .head(top_n)
        .reset_index(drop=True)
    )

    return top_by_volume, top_by_revenue, top_by_avg_price

# -------------------------
# Product Drift Detection
# -------------------------
def compute_product_drift(base_df, curr_df):
    empty_df = pd.DataFrame(columns=["product", "baseline_pct", "current_pct", "change"])

    if base_df is None or curr_df is None or base_df.empty or curr_df.empty:
        return 0.0, empty_df

    if "Description" not in base_df.columns or "Description" not in curr_df.columns:
        return 0.0, empty_df

    if "TotalPrice" not in base_df.columns or "TotalPrice" not in curr_df.columns:
        return 0.0, empty_df

    base_prod = base_df.groupby("Description")["TotalPrice"].sum()
    curr_prod = curr_df.groupby("Description")["TotalPrice"].sum()

    if base_prod.empty or curr_prod.empty:
        return 0.0, empty_df

    base_total = float(base_prod.sum())
    curr_total = float(curr_prod.sum())

    if base_total <= 0 or curr_total <= 0:
        return 0.0, empty_df

    base_dist = base_prod / base_total
    curr_dist = curr_prod / curr_total

    all_products = base_dist.index.union(curr_dist.index)

    base_dist = base_dist.reindex(all_products, fill_value=0)
    curr_dist = curr_dist.reindex(all_products, fill_value=0)

    drift_score = float((curr_dist - base_dist).abs().sum())

    drift_df = pd.DataFrame({
        "product": all_products,
        "baseline_pct": base_dist.values,
        "current_pct": curr_dist.values,
        "change": (curr_dist - base_dist).values
    }).sort_values(by="change", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    return drift_score, drift_df


# -------------------------
# Segment-Level Product Shift
# -------------------------
def segment_product_shift(base_df, curr_df, base_seg, curr_seg):
    empty_df = pd.DataFrame(columns=[
        "segment",
        "baseline_top_product",
        "current_top_product",
        "changed"
    ])

    if base_df is None or curr_df is None or base_seg is None or curr_seg is None:
        return empty_df

    if base_df.empty or curr_df.empty or base_seg.empty or curr_seg.empty:
        return empty_df

    if "Customer ID" not in base_df.columns or "Customer ID" not in curr_df.columns:
        return empty_df

    if "Customer ID" not in base_seg.columns or "Customer ID" not in curr_seg.columns:
        return empty_df

    if "segment" not in base_seg.columns or "segment" not in curr_seg.columns:
        return empty_df

    base_merged = base_df.merge(base_seg[["Customer ID", "segment"]], on="Customer ID", how="inner")
    curr_merged = curr_df.merge(curr_seg[["Customer ID", "segment"]], on="Customer ID", how="inner")

    if base_merged.empty or curr_merged.empty:
        return empty_df

    segments = sorted(set(base_merged["segment"].dropna().unique()).union(set(curr_merged["segment"].dropna().unique())))

    results = []

    for seg in segments:
        base_seg_df = base_merged[base_merged["segment"] == seg]
        curr_seg_df = curr_merged[curr_merged["segment"] == seg]

        if not base_seg_df.empty and "TotalPrice" in base_seg_df.columns:
            base_top = base_seg_df.groupby("Description")["TotalPrice"].sum().idxmax()
        else:
            base_top = "None"

        if not curr_seg_df.empty and "TotalPrice" in curr_seg_df.columns:
            curr_top = curr_seg_df.groupby("Description")["TotalPrice"].sum().idxmax()
        else:
            curr_top = "None"

        base_top_clean = str(base_top).strip() if pd.notna(base_top) else "No dominant product"
        curr_top_clean = str(curr_top).strip() if pd.notna(curr_top) else "No dominant product"

        if base_top_clean in ["", "nan", "None", "<NA>"]:
            base_top_clean = "No dominant product"
        if curr_top_clean in ["", "nan", "None", "<NA>"]:
            curr_top_clean = "No dominant product"

        if base_top_clean == "No dominant product" or curr_top_clean == "No dominant product":
            changed_flag = False  # treat as insufficient data
        else:
            changed_flag = base_top_clean != curr_top_clean

        results.append({
            "segment": seg,
            "baseline_top_product": base_top_clean,
            "current_top_product": curr_top_clean,
            "changed": changed_flag
        })

    return pd.DataFrame(results)

# -------------------------
# Counterfactual Simulation Helpers
# -------------------------
def normalize_level(value, default="medium"):
    if value is None:
        return default
    return str(value).strip().lower()

def get_cost_multiplier(level):
    return COST_MULTIPLIER.get(normalize_level(level), COST_MULTIPLIER["medium"])

def get_risk_multiplier(level):
    return RISK_MULTIPLIER.get(normalize_level(level), RISK_MULTIPLIER["medium"])

def strategy_targets_segment(strategy, segment):
    focus = strategy.get("segment_focus", [])

    if isinstance(focus, str):
        focus = [focus]

    normalized_focus = [str(x).strip().lower() for x in focus]

    if "all" in normalized_focus or "*" in normalized_focus:
        return True

    return str(segment).strip().lower() in normalized_focus

def simulate_recency_change(original_change, effect):
    """
    Recency: positive change is harmful.
    Negative effect should reduce harmful positive drift.
    """
    if original_change >= 0:
        return original_change * (1 + effect)
    return original_change * (1 - effect)

def simulate_positive_metric_change(original_change, effect):
    """
    Frequency/Monetary: negative change is harmful.
    Positive effect should reduce harmful negative drift.
    """
    if original_change >= 0:
        return original_change * (1 + effect)
    return original_change * (1 - effect)

def harmful_recency(change):
    return max(float(change or 0), 0.0)

def harmful_frequency(change):
    return max(-float(change or 0), 0.0)

def harmful_monetary(change):
    return max(-float(change or 0), 0.0)

def compute_dynamic_weights(row):
    recency_baseline = float(row.get("recency_baseline", 0) or 0)
    frequency_baseline = float(row.get("frequency_baseline", 0) or 0)
    monetary_baseline = float(row.get("monetary_baseline", 0) or 0)

    recency_change = float(row.get("recency_change", 0) or 0)
    frequency_change = float(row.get("frequency_change", 0) or 0)
    monetary_change = float(row.get("monetary_change", 0) or 0)

    harmful_r = harmful_recency(recency_change)
    harmful_f = harmful_frequency(frequency_change)
    harmful_m = harmful_monetary(monetary_change)

    severity_r = harmful_r / max(abs(recency_baseline), 1.0)
    severity_f = harmful_f / max(abs(frequency_baseline), 1.0)
    severity_m = harmful_m / max(abs(monetary_baseline), 1.0)

    total_severity = severity_r + severity_f + severity_m

    if total_severity <= EPS:
        return {
            "harmful_recency": harmful_r,
            "harmful_frequency": harmful_f,
            "harmful_monetary": harmful_m,
            "severity_r": severity_r,
            "severity_f": severity_f,
            "severity_m": severity_m,
            "weight_recency": 0.0,
            "weight_frequency": 0.0,
            "weight_monetary": 0.0,
            "total_harmful_severity": 0.0,
            "has_harmful_drift": False
        }

    return {
        "harmful_recency": harmful_r,
        "harmful_frequency": harmful_f,
        "harmful_monetary": harmful_m,
        "severity_r": severity_r,
        "severity_f": severity_f,
        "severity_m": severity_m,
        "weight_recency": severity_r / total_severity,
        "weight_frequency": severity_f / total_severity,
        "weight_monetary": severity_m / total_severity,
        "total_harmful_severity": total_severity,
        "has_harmful_drift": True
    }

def get_primary_behavior_driver(row):
    """
    Determine the dominant harmful drift driver using the same
    normalized severity weights used by the strategy engine.
    """
    dynamic = compute_dynamic_weights(row)

    if not dynamic["has_harmful_drift"]:
        return "Mixed / Stable"

    driver_weights = {
        "Recency": float(dynamic.get("weight_recency", 0) or 0),
        "Frequency": float(dynamic.get("weight_frequency", 0) or 0),
        "Monetary": float(dynamic.get("weight_monetary", 0) or 0),
    }

    return max(driver_weights, key=driver_weights.get)

def bounded_reduction_score(original_harmful, simulated_harmful):
    if original_harmful <= EPS:
        return 0.0

    reduction = original_harmful - simulated_harmful
    score = reduction / original_harmful
    return float(max(0.0, min(1.0, score)))

def compute_redistribution_severity(pct_change):
    """
    Convert raw percentage-point redistribution into a 0-1 scale.
    Example:
      26.51% -> 0.2651
    This makes it comparable to normalized harmful severity terms.
    """
    return abs(float(pct_change or 0)) / 100.0

def get_urgency_label(priority_score, has_harmful_drift):
    if not has_harmful_drift:
        return "Low"

    if priority_score >= 0.75:
        return "Critical"
    if priority_score >= 0.50:
        return "High"
    if priority_score >= 0.25:
        return "Moderate"
    return "Low"

def build_segment_summary_text(row):
    dynamic = compute_dynamic_weights(row)

    if not dynamic["has_harmful_drift"]:
        return (
            f"{row.get('segment', 'This segment')} does not show harmful RFM deterioration "
            f"in the selected period."
        )

    weight_pairs = [
        ("recency", dynamic["weight_recency"]),
        ("frequency", dynamic["weight_frequency"]),
        ("monetary", dynamic["weight_monetary"])
    ]
    active_drivers = [(name, weight) for name, weight in weight_pairs if weight > 0]
    active_drivers.sort(key=lambda x: x[1], reverse=True)

    driver_text = ", ".join([f"{name} ({weight:.0%})" for name, weight in active_drivers])

    return (
        f"{row.get('segment', 'This segment')} shows harmful drift mainly in {driver_text}. "
        f"Strategies are ranked by how well they correct the main harmful drift drivers, then adjusted for cost and risk."
    )

def build_fit_note(result_row):
    rec_imp = float(result_row.get("recency_improvement_norm", 0) or 0)
    freq_imp = float(result_row.get("frequency_improvement_norm", 0) or 0)
    mon_imp = float(result_row.get("monetary_improvement_norm", 0) or 0)

    freq_weight = float(result_row.get("weight_frequency", 0) or 0)
    mon_weight = float(result_row.get("weight_monetary", 0) or 0)
    rec_weight = float(result_row.get("weight_recency", 0) or 0)

    cost_level = str(result_row.get("cost_level", "unknown")).title()
    risk_level = str(result_row.get("risk_level", "unknown")).title()

    # Strategy note should distinguish between balanced and single-metric fit.
    if freq_imp > 0 and mon_imp > 0 and (freq_weight > 0 or mon_weight > 0):
        if abs(freq_imp - mon_imp) <= 0.03:
            return f"Balanced frequency + spending recovery · {cost_level} cost · {risk_level} risk"

    impact_pairs = [
        ("recency", rec_imp),
        ("frequency", freq_imp),
        ("monetary", mon_imp)
    ]
    impact_pairs.sort(key=lambda x: x[1], reverse=True)

    best_area, best_score = impact_pairs[0]

    if best_score <= 0:
        return f"Weak fit · {cost_level} cost · {risk_level} risk"

    note_map = {
        "recency": "Strongest recency recovery",
        "frequency": "Strongest frequency recovery",
        "monetary": "Strongest spending recovery"
    }

    return f"{note_map[best_area]} · {cost_level} cost · {risk_level} risk"

def build_strategy_explanation(result_row):
    if not bool(result_row.get("has_harmful_drift", False)):
        return "No strong intervention is required as no harmful behavioral deterioration is detected."

    segment = result_row.get("segment", "This segment")
    strategy = result_row.get("strategy_name", "This strategy")

    recency_impact = float(result_row.get("recency_improvement_norm", 0) or 0)
    frequency_impact = float(result_row.get("frequency_improvement_norm", 0) or 0)
    monetary_impact = float(result_row.get("monetary_improvement_norm", 0) or 0)

    cost_level = str(result_row.get("cost_level", "unknown")).title()
    risk_level = str(result_row.get("risk_level", "unknown")).title()

    # Identify main improvement driver
    impacts = {
        "recency": recency_impact,
        "frequency": frequency_impact,
        "monetary": monetary_impact
    }

    main_driver = max(impacts, key=impacts.get)

    driver_text_map = {
        "recency": "customer re-engagement",
        "frequency": "purchase frequency improvement",
        "monetary": "customer spending increase"
    }

    driver_text = driver_text_map.get(main_driver, "customer behavior improvement")

    return (
        f"{strategy} is recommended for the '{segment}' segment as it directly targets {driver_text}. "
        f"This strategy is expected to improve overall customer behavior by addressing the primary cause of drift. "
        f"It operates at a {cost_level.lower()} cost level with {risk_level.lower()} risk, making it a balanced and practical intervention."
    )

def compute_segment_priority_from_row(row):
    pct_change = float(row.get("pct_change", 0) or 0)
    redistribution_severity = compute_redistribution_severity(pct_change)

    dynamic = compute_dynamic_weights(row)
    total_harmful_severity = dynamic["total_harmful_severity"]

    # Stronger and defensible:
    # normalized redistribution severity + harmful RFM severity on comparable scales
    priority_score = (0.25 * redistribution_severity) + (0.75 * total_harmful_severity)
    urgency_label = get_urgency_label(priority_score, dynamic["has_harmful_drift"])

    return {
        "redistribution_severity": redistribution_severity,
        "priority_score": priority_score,
        "urgency_label": urgency_label,
        "total_harmful_severity": total_harmful_severity,
        "has_harmful_drift": dynamic["has_harmful_drift"],
        "severity_r": dynamic["severity_r"],
        "severity_f": dynamic["severity_f"],
        "severity_m": dynamic["severity_m"],
        "weight_recency": dynamic["weight_recency"],
        "weight_frequency": dynamic["weight_frequency"],
        "weight_monetary": dynamic["weight_monetary"],
        "segment_summary_text": build_segment_summary_text(row)
    }

# -------------------------
# Counterfactual Simulation
# -------------------------
def simulate_counterfactual_strategies(drift_df, strategy_library):
    results = []

    if drift_df.empty:
        return pd.DataFrame()

    for _, row in drift_df.iterrows():
        segment = row.get("segment", "")

        recency_baseline = float(row.get("recency_baseline", 0) or 0)
        frequency_baseline = float(row.get("frequency_baseline", 0) or 0)
        monetary_baseline = float(row.get("monetary_baseline", 0) or 0)

        recency_current = float(row.get("recency_current", 0) or 0)
        frequency_current = float(row.get("frequency_current", 0) or 0)
        monetary_current = float(row.get("monetary_current", 0) or 0)

        recency_change = float(row.get("recency_change", 0) or 0)
        frequency_change = float(row.get("frequency_change", 0) or 0)
        monetary_change = float(row.get("monetary_change", 0) or 0)

        pct_change = float(row.get("pct_change", 0) or 0)

        dynamic = compute_dynamic_weights(row)

        if not dynamic["has_harmful_drift"]:
            continue

        relevant_strategies = [
            s for s in strategy_library
            if strategy_targets_segment(s, segment)
        ]

        for strategy in relevant_strategies:
            recency_effect = float(strategy.get("recency_effect", 0) or 0)
            frequency_effect = float(strategy.get("frequency_effect", 0) or 0)
            monetary_effect = float(strategy.get("monetary_effect", 0) or 0)

            simulated_recency_change = simulate_recency_change(recency_change, recency_effect)
            simulated_frequency_change = simulate_positive_metric_change(frequency_change, frequency_effect)
            simulated_monetary_change = simulate_positive_metric_change(monetary_change, monetary_effect)

            simulated_harmful_r = harmful_recency(simulated_recency_change)
            simulated_harmful_f = harmful_frequency(simulated_frequency_change)
            simulated_harmful_m = harmful_monetary(simulated_monetary_change)

            recency_improvement = dynamic["harmful_recency"] - simulated_harmful_r
            frequency_improvement = dynamic["harmful_frequency"] - simulated_harmful_f
            monetary_improvement = dynamic["harmful_monetary"] - simulated_harmful_m

            recency_improvement = max(recency_improvement, 0.0)
            frequency_improvement = max(frequency_improvement, 0.0)
            monetary_improvement = max(monetary_improvement, 0.0)

            recency_improvement_norm = bounded_reduction_score(
                dynamic["harmful_recency"],
                simulated_harmful_r
            )
            frequency_improvement_norm = bounded_reduction_score(
                dynamic["harmful_frequency"],
                simulated_harmful_f
            )
            monetary_improvement_norm = bounded_reduction_score(
                dynamic["harmful_monetary"],
                simulated_harmful_m
            )

            impact_score = (
                dynamic["weight_recency"] * recency_improvement_norm +
                dynamic["weight_frequency"] * frequency_improvement_norm +
                dynamic["weight_monetary"] * monetary_improvement_norm
            )

            cost_multiplier = get_cost_multiplier(strategy.get("cost_level", "medium"))
            risk_multiplier = get_risk_multiplier(strategy.get("risk_level", "medium"))

            recommendation_score = impact_score * cost_multiplier * risk_multiplier

            simulated_recency_value = recency_current - recency_change + simulated_recency_change
            simulated_frequency_value = frequency_current - frequency_change + simulated_frequency_change
            simulated_monetary_value = monetary_current - monetary_change + simulated_monetary_change

            result_row = {
                "segment": segment,
                "strategy_name": strategy["name"],
                "objective": strategy["objective"],
                "description": strategy["description"],
                "cost_level": strategy["cost_level"],
                "risk_level": strategy["risk_level"],

                "pct_change": pct_change,

                "recency_baseline": recency_baseline,
                "frequency_baseline": frequency_baseline,
                "monetary_baseline": monetary_baseline,

                "recency_current": recency_current,
                "frequency_current": frequency_current,
                "monetary_current": monetary_current,

                "original_recency_change": recency_change,
                "original_frequency_change": frequency_change,
                "original_monetary_change": monetary_change,

                "simulated_recency_change": simulated_recency_change,
                "simulated_frequency_change": simulated_frequency_change,
                "simulated_monetary_change": simulated_monetary_change,

                "simulated_recency_value": simulated_recency_value,
                "simulated_frequency_value": simulated_frequency_value,
                "simulated_monetary_value": simulated_monetary_value,

                "harmful_recency": dynamic["harmful_recency"],
                "harmful_frequency": dynamic["harmful_frequency"],
                "harmful_monetary": dynamic["harmful_monetary"],

                "severity_r": dynamic["severity_r"],
                "severity_f": dynamic["severity_f"],
                "severity_m": dynamic["severity_m"],

                "weight_recency": dynamic["weight_recency"],
                "weight_frequency": dynamic["weight_frequency"],
                "weight_monetary": dynamic["weight_monetary"],
                "total_harmful_severity": dynamic["total_harmful_severity"],

                "recency_improvement": recency_improvement,
                "frequency_improvement": frequency_improvement,
                "monetary_improvement": monetary_improvement,

                "recency_improvement_norm": recency_improvement_norm,
                "frequency_improvement_norm": frequency_improvement_norm,
                "monetary_improvement_norm": monetary_improvement_norm,

                "impact_score": impact_score,
                "cost_multiplier": cost_multiplier,
                "risk_multiplier": risk_multiplier,
                "recommendation_score": recommendation_score,
                "has_harmful_drift": dynamic["has_harmful_drift"]
            }

            result_row["fit_note"] = build_fit_note(result_row)
            result_row["recommendation_explanation"] = build_strategy_explanation(result_row)
            results.append(result_row)

    result_df = pd.DataFrame(results)

    if result_df.empty:
        return result_df

    result_df = result_df.sort_values(
        ["segment", "recommendation_score", "impact_score", "cost_multiplier", "risk_multiplier"],
        ascending=[True, False, False, False, False]
    ).reset_index(drop=True)

    return result_df

def get_best_strategies(simulation_df):
    if simulation_df.empty:
        return pd.DataFrame()

    filtered = simulation_df[simulation_df["has_harmful_drift"] == True].copy()

    if filtered.empty:
        return pd.DataFrame()

    best_df = (
        filtered.sort_values(
            ["segment", "recommendation_score", "impact_score", "cost_multiplier", "risk_multiplier"],
            ascending=[True, False, False, False, False]
        )
        .groupby("segment")
        .head(1)
        .reset_index(drop=True)
    )

    return best_df

def build_priority_segment_table(drift_df):
    if drift_df.empty:
        return pd.DataFrame()

    enriched_rows = []
    for _, row in drift_df.iterrows():
        info = compute_segment_priority_from_row(row.to_dict())
        new_row = row.to_dict()
        new_row.update(info)
        enriched_rows.append(new_row)

    priority_df = pd.DataFrame(enriched_rows)

    if priority_df.empty:
        return priority_df

    priority_df = priority_df.sort_values(
        ["has_harmful_drift", "priority_score", "redistribution_severity"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    return priority_df
def generate_report_charts(dataset_id, context):
    charts = {}

    drift_df = context["drift_df"].copy()

    # 1. Baseline vs Current Segment Distribution
    if not drift_df.empty and {"segment", "pct_baseline", "pct_current"}.issubset(drift_df.columns):
        plot_df = drift_df[["segment", "pct_baseline", "pct_current"]].copy()
        plot_df = plot_df.sort_values("segment")

        x = np.arange(len(plot_df))
        width = 0.35

        plt.figure(figsize=(8, 4.5))
        plt.bar(x - width / 2, plot_df["pct_baseline"], width, label="Baseline")
        plt.bar(x + width / 2, plot_df["pct_current"], width, label="Current")
        plt.xticks(x, plot_df["segment"], rotation=20, ha="right")
        plt.ylabel("Customer Distribution (%)")
        plt.title("Baseline vs Current Segment Distribution")
        plt.legend()
        plt.tight_layout()

        dist_chart_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_baseline_vs_current_segments.png")
        plt.savefig(dist_chart_path, bbox_inches="tight")
        plt.close()

        charts["baseline_current_chart"] = dist_chart_path

    # 2. Priority Score by Segment
    priority_df = context["priority_df"].copy()
    if not priority_df.empty and {"segment", "priority_score"}.issubset(priority_df.columns):
        plt.figure(figsize=(8, 4.5))
        plt.bar(priority_df["segment"], priority_df["priority_score"])
        plt.xticks(rotation=20, ha="right")
        plt.ylabel("Priority Score")
        plt.title("Priority Score by Segment")
        plt.tight_layout()

        priority_chart_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_priority_score_chart.png")
        plt.savefig(priority_chart_path, bbox_inches="tight")
        plt.close()

        charts["priority_chart"] = priority_chart_path

    # 3. Elbow Chart
    if not context["elbow_df"].empty and {"k", "inertia"}.issubset(context["elbow_df"].columns):
        plt.figure(figsize=(6, 4))
        plt.plot(context["elbow_df"]["k"], context["elbow_df"]["inertia"], marker="o")
        plt.title("Elbow Method for K-Means")
        plt.xlabel("K")
        plt.ylabel("Inertia")
        plt.tight_layout()

        elbow_chart_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_elbow_chart.png")
        plt.savefig(elbow_chart_path, bbox_inches="tight")
        plt.close()

        charts["elbow_chart"] = elbow_chart_path

    return charts

def get_available_months_for_dataset(dataset_id):
    with engine.begin() as conn:
        dataset_row = conn.execute(
            text("SELECT saved_path FROM datasets WHERE dataset_id = :dataset_id"),
            {"dataset_id": dataset_id}
        ).mappings().first()

    if not dataset_row:
        return []

    saved_path = dataset_row["saved_path"]

    if not saved_path or not os.path.exists(saved_path):
        return []

    try:
        df = pd.read_csv(saved_path)
    except Exception:
        return []

    if "InvoiceDate" not in df.columns:
        return []

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])

    if df.empty:
        return []

    df["month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    months = sorted(df["month"].dropna().unique().tolist())
    return months

def load_dataset_analysis_context(dataset_id, selected_base_month=None, selected_curr_month=None):
    segments_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_kmeans_segments.csv")
    elbow_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_elbow.csv")
    if selected_base_month and selected_curr_month:
        pair_product_pref_volume_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_segment_product_preferences_volume_{selected_base_month}_vs_{selected_curr_month}.csv"
        )
        pair_product_pref_revenue_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_segment_product_preferences_revenue_{selected_base_month}_vs_{selected_curr_month}.csv"
        )
        pair_product_pref_avg_price_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_segment_product_preferences_avg_price_{selected_base_month}_vs_{selected_curr_month}.csv"
        )

        if os.path.exists(pair_product_pref_volume_path):
            product_pref_volume_path = pair_product_pref_volume_path
        else:
            product_pref_volume_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_volume.csv")

        if os.path.exists(pair_product_pref_revenue_path):
            product_pref_revenue_path = pair_product_pref_revenue_path
        else:
            product_pref_revenue_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_revenue.csv")

        if os.path.exists(pair_product_pref_avg_price_path):
            product_pref_avg_price_path = pair_product_pref_avg_price_path
        else:
            product_pref_avg_price_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_avg_price.csv")
    else:
        product_pref_volume_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_volume.csv")
        product_pref_revenue_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_revenue.csv")
        product_pref_avg_price_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_avg_price.csv")
    
    best_strategy_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_best_strategies.csv")
    simulation_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_strategy_simulation.csv")
    priority_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_priority_segments.csv")
    timeline_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_drift_timeline.csv")
    forecast_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_forecast.json")
    product_drift_path = None
    segment_shift_path = None
    drift_path = None

    if selected_base_month and selected_curr_month:
        explicit_drift_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_drift_report_{selected_base_month}_vs_{selected_curr_month}.csv"
        )
        if os.path.exists(explicit_drift_path):
            drift_path = explicit_drift_path
        
        explicit_product_drift_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_product_drift_{selected_base_month}_vs_{selected_curr_month}.csv"
        )
        if os.path.exists(explicit_product_drift_path):
            product_drift_path = explicit_product_drift_path

        explicit_segment_shift_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_segment_product_shift_{selected_base_month}_vs_{selected_curr_month}.csv"
        )
        if os.path.exists(explicit_segment_shift_path):
            segment_shift_path = explicit_segment_shift_path

    if drift_path is None:
        drift_candidates = sorted([
            f for f in os.listdir(PROCESSED_DIR)
            if f.startswith(f"{dataset_id}_drift_report_") and f.endswith(".csv")
        ])

        if drift_candidates:
            drift_path = os.path.join(PROCESSED_DIR, drift_candidates[-1])

    if not os.path.exists(segments_path) or not os.path.exists(elbow_path) or not drift_path:
        return None

    seg_full = safe_read_csv(segments_path)
    product_drift_df = safe_read_csv(product_drift_path) if product_drift_path else pd.DataFrame()
    segment_shift_df = safe_read_csv(segment_shift_path) if segment_shift_path else pd.DataFrame()
    segment_shift_df = clean_segment_shift_table(segment_shift_df)

    product_drift_chart = prepare_product_drift_chart_data(product_drift_df, top_n=8)
    segment_shift_chart = prepare_segment_shift_chart_data(segment_shift_df)
    print("DEBUG selected months:", selected_base_month, selected_curr_month)
    print("DEBUG loaded product_drift_path:", product_drift_path)
    print("DEBUG loaded segment_shift_path:", segment_shift_path)
    print("DEBUG loaded product_drift_df rows:", len(product_drift_df))
    print("DEBUG loaded segment_shift_df rows:", len(segment_shift_df))
    elbow_df = safe_read_csv(elbow_path)
    drift_df = safe_read_csv(drift_path)

    priority_df = safe_read_csv(priority_path)
    if priority_df.empty and not drift_df.empty:
        priority_df = build_priority_segment_table(drift_df)

    product_pref_volume_df = safe_read_csv(product_pref_volume_path)
    product_pref_revenue_df = safe_read_csv(product_pref_revenue_path)
    product_pref_avg_price_df = safe_read_csv(product_pref_avg_price_path)

    best_strategy_df = safe_read_csv(best_strategy_path)
    simulation_df = safe_read_csv(simulation_path)
    timeline_df = safe_read_csv(timeline_path)
    if seg_full.empty:
        return None
    # ✅ NEW: Load forecast
    forecast_result = {
        "forecast_available": False,
        "predicted_drift": None,
        "forecast_risk": "N/A"
    }

    if os.path.exists(forecast_path):
        with open(forecast_path, "r") as forecast_file:
            forecast_result = json.load(forecast_file)

    base_month = "unknown"
    curr_month = "unknown"
    try:
        filename_only = os.path.basename(drift_path)
        month_part = filename_only.split("_drift_report_")[1].replace(".csv", "")
        base_month, curr_month = month_part.split("_vs_")
    except Exception:
        pass

    drift_score = float(drift_df["pct_change"].abs().sum() / 2) if "pct_change" in drift_df.columns else 0.0
    drift_top = drift_df.sort_values("pct_change", key=lambda s: s.abs(), ascending=False).head(10) if "pct_change" in drift_df.columns else drift_df.head(10)

    segment_product_volume_map = {}
    if not product_pref_volume_df.empty and "segment" in product_pref_volume_df.columns:
        for segment_name, group in product_pref_volume_df.groupby("segment"):
            segment_product_volume_map[segment_name] = group.to_dict(orient="records")

    segment_product_revenue_map = {}
    if not product_pref_revenue_df.empty and "segment" in product_pref_revenue_df.columns:
        for segment_name, group in product_pref_revenue_df.groupby("segment"):
            segment_product_revenue_map[segment_name] = group.to_dict(orient="records")

    segment_product_avg_price_map = {}
    if not product_pref_avg_price_df.empty and "segment" in product_pref_avg_price_df.columns:
        for segment_name, group in product_pref_avg_price_df.groupby("segment"):
            segment_product_avg_price_map[segment_name] = group.to_dict(orient="records")

    if drift_score < 10:
        drift_level = "Low Drift"
        drift_color = "green"
    elif drift_score < 25:
        drift_level = "Moderate Drift"
        drift_color = "orange"
    else:
        drift_level = "High Drift"
        drift_color = "red"

    top_shift_segment = "N/A"
    top_shift_value = 0.0
    if not drift_top.empty and "segment" in drift_top.columns and "pct_change" in drift_top.columns:
        top_shift_segment = drift_top.iloc[0]["segment"]
        top_shift_value = float(drift_top.iloc[0]["pct_change"])

    priority_action_segment = "N/A"
    priority_action_score = 0.0
    priority_urgency_label = "Low"
    priority_has_harmful_drift = False
    priority_summary_text = "No harmful deterioration detected."

    if not priority_df.empty and "segment" in priority_df.columns:
        priority_row = priority_df.iloc[0]
        priority_action_segment = priority_row.get("segment", "N/A")
        priority_action_score = float(priority_row.get("priority_score", 0) or 0)
        priority_urgency_label = priority_row.get("urgency_label", "Low")
        priority_has_harmful_drift = bool(priority_row.get("has_harmful_drift", False))

        if priority_has_harmful_drift:
            priority_summary_text = (
                f"The '{priority_action_segment}' segment has been identified as the highest priority for intervention.\n\n"

                f"This segment shows clear signs of behavioral decline, particularly in terms of reduced engagement and lower spending activity.\n\n"

                f"This indicates that previously valuable customers are becoming less active, which may lead to revenue loss if not addressed promptly.\n\n"

                f"Immediate strategic action is recommended to re-engage these customers and stabilize their purchasing behavior."
            )
        else:
            priority_summary_text = (
                f"The {priority_action_segment} segment shows behavioral change, "
                f"but no harmful RFM deterioration is currently detected."
            )
    
    vip_top_product = "N/A"

    vip_segment_candidates = [
        "VIP - High Value Loyal",
        "VIP / High Value Loyal"
    ]

    for vip_segment_name in vip_segment_candidates:
        if vip_segment_name in segment_product_revenue_map:
            vip_products = segment_product_revenue_map[vip_segment_name]
            if len(vip_products) > 0:
                vip_top_product = vip_products[0].get("Description", "N/A")
                break

    recommended_action = "No high-priority intervention is required."
    if priority_has_harmful_drift and not best_strategy_df.empty and "segment" in best_strategy_df.columns:
        best_match = best_strategy_df[best_strategy_df["segment"] == priority_action_segment]
        if not best_match.empty:
            strategy_name = best_match.iloc[0].get("strategy_name", "Unknown Strategy")
            fit_note = best_match.iloc[0].get("fit_note", "")
            recommended_action = f"{strategy_name} — {fit_note}" if fit_note else strategy_name

    simulation_rows = []
    if priority_has_harmful_drift and not simulation_df.empty and "segment" in simulation_df.columns:
        sim_match = simulation_df[simulation_df["segment"] == priority_action_segment].copy()
        if not sim_match.empty:
            sim_match = sim_match.sort_values(
                ["recommendation_score", "impact_score", "cost_multiplier", "risk_multiplier"],
                ascending=[False, False, False, False]
            ).head(5)
            simulation_rows = sim_match.to_dict(orient="records")
    
    timeline_summary_text = "No sufficient monthly history is available for drift timeline analysis."
    chart_timeline = {
        "labels": [],
        "drift_scores": [],
        "priority_scores": [],
        "high_drift_points": [],
        "early_warning_points": []
    }

    if not timeline_df.empty:
        chart_timeline = {
            "labels": timeline_df["period_label"].tolist(),
            "drift_scores": timeline_df["drift_score"].tolist(),
            "priority_scores": timeline_df["priority_score"].tolist(),
            "high_drift_points": [
                float(row["drift_score"]) if bool(row["high_drift_alert"]) else None
                for _, row in timeline_df.iterrows()
            ],
            "early_warning_points": [
                float(row["drift_score"]) if bool(row["early_warning"]) else None
                for _, row in timeline_df.iterrows()
            ]
        }

        max_row = timeline_df.iloc[timeline_df["drift_score"].idxmax()]
        warning_count = int(timeline_df["early_warning"].sum())

        timeline_summary_text = (
            f"The highest month-to-month drift occurred during {max_row['period_label']} "
            f"with a drift score of {float(max_row['drift_score']):.2f}. "
            f"The system detected {warning_count} early warning signal(s) based on consecutive upward drift movement."
        )

    # -------------------------
    # Semantic fallback flags
    # -------------------------
    max_priority_score = 0.0
    if not priority_df.empty and "priority_score" in priority_df.columns:
        max_priority_score = safe_numeric_max(priority_df["priority_score"], default=0.0)

    no_strategy_needed = priority_df.empty or is_effectively_zero(max_priority_score)

    has_meaningful_drift = (
        not drift_df.empty and
        not is_effectively_zero(drift_score) and
        not all_pct_changes_zero(drift_df)
    )

    timeline_total_drift = 0.0
    if not timeline_df.empty and "drift_score" in timeline_df.columns:
        timeline_total_drift = safe_numeric_sum(timeline_df["drift_score"], default=0.0)

    has_meaningful_timeline = (
        not timeline_df.empty and
        not is_effectively_zero(timeline_total_drift)
    )

    weak_product_signal = True
    if not product_pref_volume_df.empty and "total_quantity" in product_pref_volume_df.columns:
        top_product_quantity = safe_numeric_max(product_pref_volume_df["total_quantity"], default=0.0)
        weak_product_signal = top_product_quantity < 5

    small_dataset = False
    if not seg_full.empty and "Customer ID" in seg_full.columns:
        unique_customers = seg_full["Customer ID"].nunique()
        small_dataset = unique_customers < 8
    # Force conservative behavior for weak/small datasets
    if small_dataset:
        no_strategy_needed = True
        has_meaningful_drift = False
        has_meaningful_timeline = False
        weak_product_signal = True

    top_product_changes = []
    if not product_drift_df.empty:
        top_product_changes = product_drift_df.head(5).to_dict(orient="records")

    segment_shift_rows = []
    if not segment_shift_df.empty:
        segment_shift_rows = segment_shift_df.to_dict(orient="records")

    product_drift_score = 0.0
    if not product_drift_df.empty and "change" in product_drift_df.columns:
        product_drift_score = float(
            pd.to_numeric(product_drift_df["change"], errors="coerce").fillna(0).abs().sum()
        )

    return {
        "segments_path": segments_path,
        "elbow_path": elbow_path,
        "drift_path": drift_path,
        "seg_full": seg_full,
        "elbow_df": elbow_df,
        "drift_df": drift_df,
        "priority_df": priority_df,
        "product_pref_volume_df": product_pref_volume_df,
        "product_pref_revenue_df": product_pref_revenue_df,
        "product_pref_avg_price_df": product_pref_avg_price_df,
        "product_drift_df": product_drift_df,
        "segment_shift_df": segment_shift_df,
        "product_drift_chart": product_drift_chart,
        "segment_shift_chart": segment_shift_chart,
        "product_drift_score": product_drift_score,
        "top_product_changes": top_product_changes,
        "segment_shift_rows": segment_shift_rows,
        "best_strategy_df": best_strategy_df,
        "simulation_df": simulation_df,
        "segment_product_volume_map": segment_product_volume_map,
        "segment_product_revenue_map": segment_product_revenue_map,
        "segment_product_avg_price_map": segment_product_avg_price_map,
        "base_month": base_month,
        "curr_month": curr_month,
        "drift_score": drift_score,
        "drift_color": drift_color,
        "drift_level": drift_level,
        "drift_top": drift_top,
        "forecast_available": forecast_result["forecast_available"],
        "predicted_drift": forecast_result["predicted_drift"],
        "forecast_risk": forecast_result["forecast_risk"],
        "top_shift_segment": top_shift_segment,
        "top_shift_value": top_shift_value,
        "priority_action_segment": priority_action_segment,
        "priority_action_score": priority_action_score,
        "priority_urgency_label": priority_urgency_label,
        "priority_has_harmful_drift": priority_has_harmful_drift,
        "priority_summary_text": priority_summary_text,
        "vip_top_product": vip_top_product,
        "recommended_action": recommended_action,
        "simulation_rows": simulation_rows,
        "timeline_df": timeline_df,
        "chart_timeline": chart_timeline,
        "timeline_summary_text": timeline_summary_text,
        "no_strategy_needed": no_strategy_needed,
        "has_meaningful_drift": has_meaningful_drift,
        "has_meaningful_timeline": has_meaningful_timeline,
        "weak_product_signal": weak_product_signal,
        "small_dataset": small_dataset,
        "max_priority_score": max_priority_score,
        "timeline_total_drift": timeline_total_drift,
    }

def recompute_month_pair_outputs(dataset_id, base_m, curr_m):
    dataset_path = get_dataset_path_by_id(dataset_id)
    if not dataset_path or not os.path.exists(dataset_path):
        return False, "Dataset file not found."

    try:
        df = pd.read_csv(dataset_path)
        df.columns = df.columns.str.strip()
    except Exception:
        return False, "Dataset file could not be read."

    if "TotalPrice" not in df.columns and {"Quantity", "Price"}.issubset(df.columns):
        df["TotalPrice"] = df["Quantity"] * df["Price"]

    df = clean_dataset(df)
    df = filter_valid_products(df)

    if df.empty:
        return False, "Dataset became empty after cleaning."

    df = add_month(df)

    base = df[df["month"] == base_m].copy()
    curr = df[df["month"] == curr_m].copy()

    if base.empty or curr.empty:
        return False, "Selected months do not contain enough transaction data."

    base_sum = build_customer_summary(base)
    curr_sum = build_customer_summary(curr)

    if base_sum.empty or curr_sum.empty:
        return False, "Selected months do not contain enough valid customer activity."

    small_dataset = len(base_sum) < 8 or len(curr_sum) < 8

    if small_dataset:
        base_seg = base_sum.copy()
        curr_seg = curr_sum.copy()

        if "segment" not in base_seg.columns:
            base_seg["segment"] = "Insufficient Data"
        if "segment" not in curr_seg.columns:
            curr_seg["segment"] = "Insufficient Data"

        drift = pd.DataFrame([{
            "segment": "Insufficient Data",
            "customers_baseline": 0,
            "pct_baseline": 0.0,
            "customers_current": 0,
            "pct_current": 0.0,
            "pct_change": 0.0,
            "recency_baseline": 0.0,
            "frequency_baseline": 0.0,
            "monetary_baseline": 0.0,
            "recency_current": 0.0,
            "frequency_current": 0.0,
            "monetary_current": 0.0,
            "recency_change": 0.0,
            "frequency_change": 0.0,
            "monetary_change": 0.0,
            "drift_type": "Stable",
            "primary_cause": "None",
            "business_impact": "No significant behavioral change",
            "recommended_action": "Monitor behavior for future changes",
            "segment_explanation": "Dataset is too small for reliable drift comparison"
        }])

        priority_df = pd.DataFrame([{
            "segment": "Insufficient Data",
            "pct_change": 0.0,
            "redistribution_severity": 0.0,
            "severity_r": 0.0,
            "severity_f": 0.0,
            "severity_m": 0.0,
            "priority_score": 0.0,
            "urgency_label": "Low",
            "has_harmful_drift": False
        }])

        simulation_df = pd.DataFrame([{
            "segment": "Insufficient Data",
            "recommended_strategy": "Monitor Only",
            "estimated_cost": 0.0,
            "estimated_risk": 0.0,
            "expected_impact": 0.0,
            "notes": "Dataset is too small for reliable strategy simulation"
        }])

        best_strategy_df = pd.DataFrame([{
            "segment": "Insufficient Data",
            "best_strategy": "Monitor Only",
            "justification": "Dataset is too small for reliable strategy selection"
        }])

        product_drift_score, product_drift_df = compute_product_drift(base, curr)

        segment_shift_df = pd.DataFrame([{
            "segment": "Insufficient Data",
            "baseline_top_product": "None",
            "current_top_product": "None",
            "changed": False
        }])

    else:
        scaler, model, cluster_to_label, base_seg = fit_kmeans_on_baseline(base_sum, k=5)
        curr_seg = apply_kmeans(curr_sum, scaler, model, cluster_to_label)

        drift, _ = compare_drift(base_seg, curr_seg)
        priority_df = build_priority_segment_table(drift)
        simulation_df = simulate_counterfactual_strategies(drift, STRATEGY_LIBRARY)
        best_strategy_df = get_best_strategies(simulation_df)

        product_drift_score, product_drift_df = compute_product_drift(base, curr)
        segment_shift_df = segment_product_shift(base, curr, base_seg, curr_seg)
        segment_shift_df = clean_segment_shift_table(segment_shift_df)

    drift_report_path = os.path.join(
        PROCESSED_DIR, f"{dataset_id}_drift_report_{base_m}_vs_{curr_m}.csv"
    )
    drift.to_csv(drift_report_path, index=False)

    product_drift_path = os.path.join(
        PROCESSED_DIR, f"{dataset_id}_product_drift_{base_m}_vs_{curr_m}.csv"
    )
    product_drift_df.to_csv(product_drift_path, index=False)

    segment_shift_path = os.path.join(
        PROCESSED_DIR, f"{dataset_id}_segment_product_shift_{base_m}_vs_{curr_m}.csv"
    )
    segment_shift_df.to_csv(segment_shift_path, index=False)

    pair_product_volume_df, pair_product_revenue_df, pair_product_avg_price_df = compute_segment_product_preferences(
        curr, curr_seg, top_n=5
    )

    pair_product_volume_df.to_csv(
        os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_volume_{base_m}_vs_{curr_m}.csv"),
        index=False
    )
    pair_product_revenue_df.to_csv(
        os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_revenue_{base_m}_vs_{curr_m}.csv"),
        index=False
    )
    pair_product_avg_price_df.to_csv(
        os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_avg_price_{base_m}_vs_{curr_m}.csv"),
        index=False
    )

    priority_df.to_csv(
        os.path.join(PROCESSED_DIR, f"{dataset_id}_priority_segments.csv"),
        index=False
    )
    simulation_df.to_csv(
        os.path.join(PROCESSED_DIR, f"{dataset_id}_strategy_simulation.csv"),
        index=False
    )
    best_strategy_df.to_csv(
        os.path.join(PROCESSED_DIR, f"{dataset_id}_best_strategies.csv"),
        index=False
    )

    return True, "OK"

def build_pdf_report_payload(dataset_id):
    context = load_dataset_analysis_context(dataset_id)
    if context is None:
        return None

    with engine.begin() as conn:
        dataset_row = conn.execute(
            text("SELECT * FROM datasets WHERE dataset_id = :dataset_id"),
            {"dataset_id": dataset_id}
        ).mappings().first()

    filename = dataset_row["filename"] if dataset_row else "Unknown File"

    drift_rows = context["drift_top"].to_dict(orient="records")
    priority_rows = context["priority_df"].head(10).to_dict(orient="records")
    simulation_rows = context["simulation_rows"]

    priority_segment = context["priority_action_segment"]
    priority_volume_products = context["segment_product_volume_map"].get(priority_segment, [])[:5]
    priority_revenue_products = context["segment_product_revenue_map"].get(priority_segment, [])[:5]
    priority_avg_price_products = context["segment_product_avg_price_map"].get(priority_segment, [])[:5]

    executive_summary = (
        f"This report analyzes customer behavioral changes between {context['base_month']} and {context['curr_month']} "
        f"using RFM segmentation and drift detection techniques.\n\n"

        f"The overall drift score of {context['drift_score']:.2f} indicates the magnitude of change in customer behavior across the two periods. "
        f"This reflects shifts in engagement, purchase frequency, and spending patterns.\n\n"

        f"The most significant redistribution occurred in the '{context['top_shift_segment']}' segment "
        f"with a change of {abs(context['top_shift_value']):.2f}%. However, redistribution alone does not determine business risk.\n\n"

        f"The '{context['priority_action_segment']}' segment has been identified as the highest priority due to harmful behavioral deterioration, "
        f"indicating reduced customer activity and potential revenue impact.\n\n"

        f"Based on strategy simulation, the recommended action is {context['recommended_action']}. "
        f"This intervention is expected to improve customer engagement and stabilize revenue trends."
        f"\n\nOverall, the findings highlight the need for timely intervention to prevent further customer disengagement and revenue decline."
    )

    drift_interpretation = (
        f"The overall drift score is {context['drift_score']:.2f}, which falls under {context['drift_level']}. "
        f"This means that customer redistribution across segments is materially different between "
        f"{context['base_month']} and {context['curr_month']}. Segment redistribution alone does not determine "
        f"priority; harmful decline in recency, frequency, and monetary behavior is also considered."
    )

    strategy_interpretation = (
        f"Strategy evaluation simulates how different interventions may address the dominant behavioral decline "
        f"drivers in the priority segment, {context['priority_action_segment']}. "
        f"Strategies are ranked using weighted corrective impact, then adjusted for implementation cost and risk. "
        f"The current top recommendation is {context['recommended_action']}. "
        f"This recommendation represents the best balance between expected behavioral recovery, business feasibility, and operational risk."
)

    product_insight = (
        "No dominant product-level drift signal was detected for this comparison period, "
        "but product preference patterns for the priority segment are still useful for campaign targeting."
    )
    if context["top_product_changes"]:
        top_product = context["top_product_changes"][0]
        product_insight = (
            f"The product '{top_product['product']}' shows the highest change in customer preference. "
            f"This suggests a meaningful shift in product demand, which should be considered in inventory planning, promotions, and segment-specific campaigns."
        )

    product_interpretation = (
        f"{product_insight}\n\n"
        f"Product insight analysis identifies which products are most relevant to the priority segment "
        f"{context['priority_action_segment']} based on purchase volume, revenue contribution, and average price. "
        f"These products can be used as anchor items in reactivation campaigns to improve response probability "
        f"through familiarity and past purchase relevance."
    )

    final_conclusion = (
        f"The analysis indicates that the {context['priority_action_segment']} segment requires the most urgent business attention. "
        f"Although {context['top_shift_segment']} showed the largest redistribution change, the highest intervention priority is determined "
        f"by harmful behavioral deterioration rather than redistribution alone. "
        f"The recommended intervention is {context['recommended_action']}. "
        f"Campaign targeting should prioritize products relevant to this segment to improve response rates and support revenue recovery."
    )

    limitation_note = (
        "Strategy effects in this system are simulated using explainable business assumptions rather than "
        "historical intervention response data or causal inference models. Therefore, the recommendations "
        "should be interpreted as decision-support scenarios rather than guaranteed business outcomes."
    )

    return {
        "dataset_id": dataset_id,
        "filename": filename,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_month": context["base_month"],
        "current_month": context["curr_month"],
        "drift_score": context["drift_score"],
        "drift_level": context["drift_level"],
        "top_shift_segment": context["top_shift_segment"],
        "top_shift_value": context["top_shift_value"],
        "priority_action_segment": context["priority_action_segment"],
        "priority_action_score": context["priority_action_score"],
        "priority_urgency_label": context["priority_urgency_label"],
        "recommended_action": context["recommended_action"],
        "priority_summary_text": context["priority_summary_text"],
        "executive_summary": executive_summary,
        "drift_interpretation": drift_interpretation,
        "strategy_interpretation": strategy_interpretation,
        "product_interpretation": product_interpretation,
        "final_conclusion": final_conclusion,
        "limitation_note": limitation_note,
        "drift_rows": drift_rows,
        "priority_rows": priority_rows,
        "simulation_rows": simulation_rows,
        "priority_volume_products": priority_volume_products,
        "priority_revenue_products": priority_revenue_products,
        "priority_avg_price_products": priority_avg_price_products,
        
    }

def send_processed_file_or_error(path, message):
    if not os.path.exists(path):
        return render_template("error.html", message=message)
    return send_file(path, as_attachment=True)

def get_dataset_path_by_id(dataset_id):
    for fname in os.listdir(UPLOAD_DIR):
        if fname.startswith(f"{dataset_id}_"):
            return os.path.join(UPLOAD_DIR, fname)
    return None

def clean_segment_shift_table(segment_shift_df):
    if segment_shift_df is None:
        return pd.DataFrame()

    if segment_shift_df.empty:
        return segment_shift_df

    df = segment_shift_df.copy()

    product_cols = ["baseline_top_product", "current_top_product"]
    for col in product_cols:
        if col in df.columns:
            df[col] = df[col].astype("string")
            df[col] = df[col].fillna("No dominant product")
            df[col] = df[col].replace({
                "nan": "No dominant product",
                "<NA>": "No dominant product",
                "None": "No dominant product",
                "": "No dominant product"
            })


    return df

def prepare_product_drift_chart_data(product_drift_df, top_n=8):
    if product_drift_df is None or product_drift_df.empty:
        return {
            "labels": [],
            "baseline_values": [],
            "current_values": [],
            "change_values": []
        }

    df = product_drift_df.copy()

    label_col = None
    for c in ["product", "description", "Description", "StockCode"]:
        if c in df.columns:
            label_col = c
            break

    baseline_col = None
    for c in ["baseline_pct", "baseline_share", "baseline_percent", "baseline"]:
        if c in df.columns:
            baseline_col = c
            break

    current_col = None
    for c in ["current_pct", "current_share", "current_percent", "current"]:
        if c in df.columns:
            current_col = c
            break

    change_col = None
    for c in ["change", "pct_change", "share_change", "delta"]:
        if c in df.columns:
            change_col = c
            break

    if not all([label_col, baseline_col, current_col, change_col]):
        return {
            "labels": [],
            "baseline_values": [],
            "current_values": [],
            "change_values": []
        }

    df = df.reindex(df[change_col].abs().sort_values(ascending=False).index).head(top_n)

    return {
        "labels": df[label_col].astype(str).tolist(),
        "baseline_values": df[baseline_col].fillna(0).round(4).tolist(),
        "current_values": df[current_col].fillna(0).round(4).tolist(),
        "change_values": df[change_col].fillna(0).round(4).tolist()
    }


def prepare_segment_shift_chart_data(segment_shift_df):
    if segment_shift_df is None or segment_shift_df.empty:
        return {
            "labels": [],
            "changed_values": [],
            "unchanged_values": []
        }

    df = segment_shift_df.copy()

    if "segment" not in df.columns or "changed" not in df.columns:
        return {
            "labels": [],
            "changed_values": [],
            "unchanged_values": []
        }

    labels = df["segment"].astype(str).tolist()
    changed_values = []
    for row in df["changed"]:
        if str(row).strip().lower() == "yes":
            changed_values.append(1)
        else:
            changed_values.append(0)
    unchanged_values = [0 if x == 1 else 1 for x in changed_values]

    return {
        "labels": labels,
        "changed_values": changed_values,
        "unchanged_values": unchanged_values
    }

# -------------------------
# AUTH ROUTES
# -------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        email = request.form["email"].strip()
        password = request.form["password"]

        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        password_hash = generate_password_hash(password)

        try:
            with engine.begin() as conn:
                conn.execute(text("""
                INSERT INTO users (username, email, password_hash, created_at)
                VALUES (:u, :e, :p, :c)
                """), {
                    "u": username,
                    "e": email,
                    "p": password_hash,
                    "c": datetime.now().isoformat()
                })

            flash("Registration successful", "success")
            return redirect(url_for("login"))

        except Exception:
            flash("User already exists", "danger")

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip()
        password = request.form["password"]

        with engine.begin() as conn:
            user = conn.execute(
                text("SELECT * FROM users WHERE email = :e"),
                {"e": email}
            ).mappings().first()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["email"] = user["email"]
            return redirect(url_for("home"))

        flash("Invalid login", "danger")

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# -------------------------
# Upload Page
# -------------------------
@app.get("/")
def home():
    if not is_logged_in():
        return redirect(url_for("login"))

    return render_template("upload.html")

# -------------------------
# Upload + Analysis
# -------------------------
@app.post("/upload")
def upload():
    if not is_logged_in():
        return redirect(url_for("login"))

    if "file" not in request.files:
        return render_template(
            "error.html",
            message="No file was received. Please choose a CSV file and try again."
        )

    f = request.files["file"]

    if f.filename == "":
        return render_template(
            "error.html",
            message="No file was selected. Please choose a CSV file before uploading."
        )

    if not f.filename.lower().endswith(".csv"):
        return render_template(
            "error.html",
            message="Invalid file type. Please upload a file in CSV format only."
        )

    dataset_id = str(uuid.uuid4())[:8]
    save_path = os.path.join(UPLOAD_DIR, f"{dataset_id}_{f.filename}")
    f.save(save_path)

    try:
        df = pd.read_csv(save_path)
        df.columns = df.columns.str.strip()
    except Exception:
        if os.path.exists(save_path):
            os.remove(save_path)
        return render_template(
            "error.html",
            message="The CSV file could not be read. Please check whether the file is corrupted, empty, or saved in an invalid CSV format."
        )

    cols = set(df.columns.astype(str))
    missing = sorted(list(REQUIRED_COLUMNS - cols))
    if missing:
        if os.path.exists(save_path):
            os.remove(save_path)
        return render_template(
            "error.html",
            message=f"Required columns are missing: {', '.join(missing)}. Please upload a dataset that includes all mandatory fields."
        )
    df = df.dropna(subset=["Customer ID", "StockCode", "Description"])

    if "TotalPrice" not in df.columns:
        df["TotalPrice"] = df["Quantity"] * df["Price"]

    df = clean_dataset(df)
    df = filter_valid_products(df)

    if df.empty:
        return render_template(
            "error.html",
            message="The dataset became empty after cleaning. This usually happens when rows contain missing customer IDs, invalid dates, or non-positive quantity/price values."
        )

    if "InvoiceDate" not in df.columns:
        if os.path.exists(save_path):
            os.remove(save_path)
        return render_template(
            "error.html",
            message="InvoiceDate column is missing after preprocessing. Please upload a valid transaction dataset."
        )


    summary = build_customer_summary(df)

    df = add_month(df)

    base_m, curr_m = get_last_two_months(df)

    if base_m is None or curr_m is None:
        return render_template(
            "error.html",
            message="Drift detection requires at least two different months of transaction data. Please upload a dataset with multi-month history."
        )

    small_dataset = len(summary) < 8

    if small_dataset:
        elbow_df = pd.DataFrame(columns=["k", "inertia"])
    else:
        elbow_df = compute_elbow_inertia(summary)

    elbow_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_elbow.csv")
    elbow_df.to_csv(elbow_path, index=False)

    if small_dataset:
        segments = summary.copy()

        if "Customer ID" not in segments.columns:
            segments["Customer ID"] = []

        if "last_purchase_date" not in segments.columns:
            segments["last_purchase_date"] = pd.NaT

        if "recency" not in segments.columns:
            segments["recency"] = 0

        if "frequency" not in segments.columns:
            segments["frequency"] = 0

        if "monetary" not in segments.columns:
            segments["monetary"] = 0

        segments["cluster"] = -1
        segments["segment"] = "Insufficient Data"
        segments["segment_explanation"] = "Dataset is too small for reliable customer segmentation"
    else:
        segments = kmeans_segment_customers(summary)

    # -------------------------------
    # 1. SAVE INTERNAL FILE (DO NOT TOUCH STRUCTURE)
    # -------------------------------
    segments_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_kmeans_segments.csv")
    segments["segment"] = segments["segment"].astype(str).str.strip()
    segments.to_csv(segments_path, index=False)

    # -------------------------------
    # 2. CREATE USER-FRIENDLY FILE
    # -------------------------------
    export_segments = segments.copy()

    # Remove technical column (not needed for business users)
    export_segments = export_segments.drop(columns=["cluster"], errors="ignore")

    # Fix date column (prevents #### in Excel)
    if "last_purchase_date" in export_segments.columns:
        export_segments["last_purchase_date"] = pd.to_datetime(
            export_segments["last_purchase_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")

    # Rename columns for readability
    export_segments = export_segments.rename(columns={
        "frequency": "Total Purchases",
        "monetary": "Total Spending",
        "recency": "Days Since Last Purchase",
        "last_purchase_date": "Last Purchase Date",
        "segment": "Customer Segment",
        "segment_explanation": "Segment Description"
    })

    # Reorder columns (important for clarity)
    export_segments = export_segments[[
        "Customer ID",
        "Customer Segment",
        "Segment Description",
        "Days Since Last Purchase",
        "Total Purchases",
        "Total Spending",
        "Last Purchase Date"
    ]]

    # Save readable CSV separately
    explained_segments_path = os.path.join(
        PROCESSED_DIR, f"{dataset_id}_customer_segments_explained.csv"
    )
    export_segments.to_csv(explained_segments_path, index=False)

    product_pref_volume_df, product_pref_revenue_df, product_pref_avg_price_df = compute_segment_product_preferences(
        df, segments, top_n=5
    )

    product_pref_volume_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_volume.csv")
    product_pref_revenue_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_revenue.csv")
    product_pref_avg_price_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_avg_price.csv")

    product_pref_volume_df.to_csv(product_pref_volume_path, index=False)
    product_pref_revenue_df.to_csv(product_pref_revenue_path, index=False)
    product_pref_avg_price_df.to_csv(product_pref_avg_price_path, index=False)

    

    # -------------------------
    # Behavioral Drift Timeline
    # -------------------------
    if small_dataset:
        timeline_df = pd.DataFrame(columns=[
            "baseline_month", "current_month", "period_label",
            "drift_score", "drift_level", "top_shift_segment",
            "top_shift_value", "priority_segment", "priority_score",
            "urgency", "high_drift_alert", "early_warning"
        ])
        forecast_result = {
            "forecast_available": False,
            "predicted_drift": None,
            "forecast_risk": "Insufficient Data"
        }
    else:
        timeline_df = compute_behavioral_drift_timeline(df, k=5)
        forecast_result = compute_drift_forecast(timeline_df)

    timeline_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_drift_timeline.csv")
    timeline_df.to_csv(timeline_path, index=False)

    forecast_json_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_forecast.json")
    with open(forecast_json_path, "w") as forecast_file:
        json.dump(forecast_result, forecast_file)

    # Create readable forecast CSV for download
    timeline_points = len(timeline_df)

    if timeline_points >= 5:
        forecast_confidence = "High"
        forecast_confidence_reason = "Forecast is based on multiple historical periods, so the drift trend is more stable."
    elif timeline_points >= 3:
        forecast_confidence = "Medium"
        forecast_confidence_reason = "Forecast is based on a moderate number of historical periods, so it is useful for directional guidance."
    elif timeline_points >= 2:
        forecast_confidence = "Low"
        forecast_confidence_reason = "Forecast is based on only a few historical periods, so reliability is limited."
    else:
        forecast_confidence = "Very Low"
        forecast_confidence_reason = "Forecast has insufficient historical trend data and should be interpreted very cautiously."

    forecast_export_df = pd.DataFrame([{
        "Predicted Next Drift Score": forecast_result.get("predicted_drift"),
        "Forecast Risk": forecast_result.get("forecast_risk"),
        "Forecast Available": forecast_result.get("forecast_available"),
        "Forecast Confidence": forecast_confidence,
        "Forecast Confidence Reason": forecast_confidence_reason
    }])

    forecast_csv_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_forecast_summary.csv")
    forecast_export_df.to_csv(forecast_csv_path, index=False)

    base = df[df["month"] == base_m]
    curr = df[df["month"] == curr_m]

    base_sum = build_customer_summary(base)
    curr_sum = build_customer_summary(curr)

    

    if base_sum.empty or curr_sum.empty:
        return render_template(
            "error.html",
            message="The selected comparison months do not contain enough valid customer activity for analysis. Please use a dataset with stronger monthly transaction coverage."
        )

    if small_dataset:
        base_seg = segments.copy()
        curr_seg = segments.copy()

        drift = pd.DataFrame([{
            "segment": "Insufficient Data",
            "customers_baseline": 0,
            "pct_baseline": 0.0,
            "customers_current": 0,
            "pct_current": 0.0,
            "pct_change": 0.0,
            "recency_baseline": 0.0,
            "frequency_baseline": 0.0,
            "monetary_baseline": 0.0,
            "recency_current": 0.0,
            "frequency_current": 0.0,
            "monetary_current": 0.0,
            "recency_change": 0.0,
            "frequency_change": 0.0,
            "monetary_change": 0.0,
            "drift_type": "Stable",
            "primary_cause": "None",
            "business_impact": "No significant behavioral change",
            "recommended_action": "Monitor behavior for future changes",
            "segment_explanation": "Dataset is too small for reliable drift comparison"
        }])

        score = 0.0

        priority_df = pd.DataFrame([{
            "segment": "Insufficient Data",
            "pct_change": 0.0,
            "redistribution_severity": 0.0,
            "severity_r": 0.0,
            "severity_f": 0.0,
            "severity_m": 0.0,
            "priority_score": 0.0,
            "urgency_label": "Low",
            "has_harmful_drift": False
        }])
        simulation_df = pd.DataFrame([{
            "segment": "Insufficient Data",
            "recommended_strategy": "Monitor Only",
            "estimated_cost": 0.0,
            "estimated_risk": 0.0,
            "expected_impact": 0.0,
            "notes": "Dataset is too small for reliable strategy simulation"
        }])

        best_strategy_df = pd.DataFrame([{
            "segment": "Insufficient Data",
            "best_strategy": "Monitor Only",
            "justification": "Dataset is too small for reliable strategy selection"
        }])
        product_drift_score = 0.0
        product_drift_df = pd.DataFrame(columns=[
            "product", "baseline_pct", "current_pct", "change"
        ])
        product_drift_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_product_drift_{base_m}_vs_{curr_m}.csv"
        )
        product_drift_df.to_csv(product_drift_path, index=False)

        segment_shift_df = pd.DataFrame([{
            "segment": "Insufficient Data",
            "baseline_top_product": "None",
            "current_top_product": "None",
            "changed": False
        }])
        segment_shift_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_segment_product_shift_{base_m}_vs_{curr_m}.csv"
        )
        segment_shift_df.to_csv(segment_shift_path, index=False)
    else:
        scaler, model, cluster_to_label, base_seg = fit_kmeans_on_baseline(base_sum, k=5)
        curr_seg = apply_kmeans(curr_sum, scaler, model, cluster_to_label)

        drift, score = compare_drift(base_seg, curr_seg)

        priority_df = build_priority_segment_table(drift)
        product_drift_score, product_drift_df = compute_product_drift(base, curr)

        product_drift_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_product_drift_{base_m}_vs_{curr_m}.csv"
        )
        product_drift_df.to_csv(product_drift_path, index=False)

        segment_shift_df = segment_product_shift(base, curr, base_seg, curr_seg)
        segment_shift_df = clean_segment_shift_table(segment_shift_df)

        segment_shift_path = os.path.join(
            PROCESSED_DIR,
            f"{dataset_id}_segment_product_shift_{base_m}_vs_{curr_m}.csv"
        )
        segment_shift_df.to_csv(segment_shift_path, index=False)
        print("DEBUG product_drift_path:", product_drift_path)
        print("DEBUG segment_shift_path:", segment_shift_path)
        print("DEBUG product_drift_df rows:", len(product_drift_df))
        print("DEBUG segment_shift_df rows:", len(segment_shift_df))

    # -------------------------
    # Month-pair-specific Product Preferences
    # Use CURRENT month transactions + CURRENT month segment labels
    # -------------------------
    pair_product_volume_df, pair_product_revenue_df, pair_product_avg_price_df = compute_segment_product_preferences(
        curr, curr_seg, top_n=5
    )

    pair_product_volume_path = os.path.join(
        PROCESSED_DIR,
        f"{dataset_id}_segment_product_preferences_volume_{base_m}_vs_{curr_m}.csv"
    )
    pair_product_revenue_path = os.path.join(
        PROCESSED_DIR,
        f"{dataset_id}_segment_product_preferences_revenue_{base_m}_vs_{curr_m}.csv"
    )
    pair_product_avg_price_path = os.path.join(
        PROCESSED_DIR,
        f"{dataset_id}_segment_product_preferences_avg_price_{base_m}_vs_{curr_m}.csv"
    )

    pair_product_volume_df.to_csv(pair_product_volume_path, index=False)
    pair_product_revenue_df.to_csv(pair_product_revenue_path, index=False)
    pair_product_avg_price_df.to_csv(pair_product_avg_price_path, index=False)

    drift_report_path = os.path.join(
            PROCESSED_DIR, f"{dataset_id}_drift_report_{base_m}_vs_{curr_m}.csv"
    )
    drift.to_csv(drift_report_path, index=False)

    priority_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_priority_segments.csv")
    priority_df.to_csv(priority_path, index=False)

    simulation_df = simulate_counterfactual_strategies(drift, STRATEGY_LIBRARY)
    simulation_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_strategy_simulation.csv")
    simulation_df.to_csv(simulation_path, index=False)

    best_strategy_df = get_best_strategies(simulation_df)
    best_strategy_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_best_strategies.csv")
    best_strategy_df.to_csv(best_strategy_path, index=False)

        
    priority_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_priority_segments.csv")

    base_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_baseline_{base_m}_segments.csv")
    curr_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_current_{curr_m}_segments.csv")
    drift_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_drift_report_{base_m}_vs_{curr_m}.csv")

    base_seg.to_csv(base_path, index=False)
    curr_seg.to_csv(curr_path, index=False)
    drift.to_csv(drift_path, index=False)
    priority_df.to_csv(priority_path, index=False)

    simulation_df = simulate_counterfactual_strategies(drift, STRATEGY_LIBRARY)
    best_strategy_df = get_best_strategies(simulation_df)

    simulation_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_strategy_simulation.csv")
    best_strategy_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_best_strategies.csv")

    simulation_df.to_csv(simulation_path, index=False)
    best_strategy_df.to_csv(best_strategy_path, index=False)

    row_count = int(len(df))
    columns_str = ",".join(df.columns.astype(str).tolist())
    uploaded_at = datetime.now().isoformat(timespec="seconds")

    with engine.begin() as conn:
        conn.execute(
            text("""
            INSERT INTO datasets (dataset_id, filename, saved_path, row_count, columns, uploaded_at)
            VALUES (:dataset_id, :filename, :saved_path, :row_count, :columns, :uploaded_at)
            """),
            {
                "dataset_id": dataset_id,
                "filename": f.filename,
                "saved_path": save_path,
                "row_count": row_count,
                "columns": columns_str,
                "uploaded_at": uploaded_at,
            },
        )

    return redirect(url_for("dashboard", dataset_id=dataset_id))

def build_dashboard_template_context(dataset_id):
    selected_base_month = request.args.get("baseline_month")
    selected_curr_month = request.args.get("current_month")

    context = load_dataset_analysis_context(
        dataset_id,
        selected_base_month=selected_base_month,
        selected_curr_month=selected_curr_month
    )
    available_months = get_available_months_for_dataset(dataset_id)

    if context is None:
        return None

    seg_dist = context["seg_full"]["segment"].value_counts().reset_index()
    seg_dist.columns = ["segment", "customers"]

    chart_segments = {
        "labels": seg_dist["segment"].tolist(),
        "values": seg_dist["customers"].tolist()
    }

    chart_elbow = {
        "labels": context["elbow_df"]["k"].tolist(),
        "values": context["elbow_df"]["inertia"].tolist()
    }
    # -------------------------
    # Top Drifted Segments Chart
    # -------------------------

    drift_distribution_chart = {
        "labels": context["drift_top"]["segment"].astype(str).tolist()[:3],
        "baseline_values": pd.to_numeric(
            context["drift_top"]["pct_baseline"],
            errors="coerce"
        ).fillna(0).round(2).tolist()[:3],
        "current_values": pd.to_numeric(
            context["drift_top"]["pct_current"],
            errors="coerce"
        ).fillna(0).round(2).tolist()[:3]
    }


    timeline_df = context["timeline_df"]
    timeline_points = len(timeline_df)

    if timeline_points >= 5:
        forecast_confidence = "High"
        forecast_confidence_reason = "Forecast is based on multiple historical periods, so the drift trend is more stable."
    elif timeline_points >= 3:
        forecast_confidence = "Medium"
        forecast_confidence_reason = "Forecast is based on a moderate number of historical periods, so it is useful for directional guidance."
    elif timeline_points >= 2:
        forecast_confidence = "Low"
        forecast_confidence_reason = "Forecast is based on only a few historical periods, so reliability is limited."
    else:
        forecast_confidence = "Very Low"
        forecast_confidence_reason = "Forecast has insufficient historical trend data and should be interpreted very cautiously."


    template_context = {
        "dataset_id": dataset_id,
        "available_months": available_months,
        "baseline_month": selected_base_month or context["base_month"],
        "current_month": selected_curr_month or context["curr_month"],
        "drift_score": round(context["drift_score"], 2),
        "drift_level": context["drift_level"],
        "drift_color": context["drift_color"],
        "chart_segments": json.dumps(chart_segments),
        "chart_elbow": json.dumps(chart_elbow),
        "chart_drift_distribution": json.dumps(drift_distribution_chart),
        "drift_rows": context["drift_top"].head(3).to_dict(orient="records"),
        "priority_rows": context["priority_df"].head(10).to_dict(orient="records"),

        "top_shift_segment": context["top_shift_segment"],
        "top_shift_value": context["top_shift_value"],

        "priority_action_segment": context["priority_action_segment"],
        "priority_action_score": context["priority_action_score"],
        "priority_urgency_label": context["priority_urgency_label"],
        "priority_has_harmful_drift": context["priority_has_harmful_drift"],

        "no_strategy_needed": context["no_strategy_needed"],
        "has_meaningful_drift": context["has_meaningful_drift"],
        "has_meaningful_timeline": context["has_meaningful_timeline"],
        "weak_product_signal": context["weak_product_signal"],
        "small_dataset": context["small_dataset"],
        "max_priority_score": context["max_priority_score"],
        "timeline_total_drift": context["timeline_total_drift"],

        "vip_top_product": context["vip_top_product"],
        "product_drift_score": round(context["product_drift_score"], 3),
        "top_product_changes": context["top_product_changes"],
        "segment_shift_rows": context["segment_shift_rows"],
        "product_drift_chart": context.get("product_drift_chart", {
            "labels": [],
            "baseline_values": [],
            "current_values": [],
            "change_values": []
        }),
        "segment_shift_chart": context.get("segment_shift_chart", {
            "labels": [],
            "changed_values": [],
            "unchanged_values": []
        }),
        "recommended_action": context["recommended_action"],
        "simulation_rows": context["simulation_rows"],
        "has_simulation": (not context["no_strategy_needed"]) and bool(context["simulation_rows"]),

        "segment_product_volume_map": context["segment_product_volume_map"],
        "segment_product_revenue_map": context["segment_product_revenue_map"],
        "segment_product_avg_price_map": context["segment_product_avg_price_map"],

        "timeline_rows": context["timeline_df"].to_dict(orient="records"),
        "chart_timeline": json.dumps(context["chart_timeline"]),
        "forecast_available": context["forecast_available"],
        "predicted_drift": context["predicted_drift"],
        "forecast_risk": context["forecast_risk"],
        "forecast_confidence": forecast_confidence,
        "forecast_confidence_reason": forecast_confidence_reason,
        "timeline_summary_text": context["timeline_summary_text"],
        "has_timeline": context["has_meaningful_timeline"],

        "has_product_preferences": (
            (
                bool(context["segment_product_volume_map"]) or
                bool(context["segment_product_revenue_map"]) or
                bool(context["segment_product_avg_price_map"])
            ) and
            (not context["weak_product_signal"])
        ),

        "downloads": {
            "segments": url_for("download_segments", dataset_id=dataset_id),
            "drift": url_for("download_drift_report", dataset_id=dataset_id),
            "elbow": url_for("download_elbow", dataset_id=dataset_id),
            "priority_segments": url_for("download_priority_segments", dataset_id=dataset_id),
            "product_preferences_volume": url_for("download_product_volume", dataset_id=dataset_id),
            "product_preferences_revenue": url_for("download_product_revenue", dataset_id=dataset_id),
            "product_preferences_avg_price": url_for("download_product_avg_price", dataset_id=dataset_id),
            "strategy_simulation": url_for("download_strategy_simulation", dataset_id=dataset_id),
            "best_strategies": url_for("download_best_strategies", dataset_id=dataset_id),
            "drift_timeline": url_for("download_drift_timeline", dataset_id=dataset_id),
            "business_report": url_for("download_business_report", dataset_id=dataset_id),
        }
    }

    return template_context

# -------------------------
# Dashboard
# -------------------------
@app.get("/dashboard/<dataset_id>")
def dashboard(dataset_id):
    if not is_logged_in():
        return redirect(url_for("login"))

    template_context = build_dashboard_template_context(dataset_id)

    if template_context is None:
        return render_template("error.html", message="Results not found for this dataset.")

    available_months = get_available_months_for_dataset(dataset_id)

    baseline_month = request.args.get("baseline_month")
    current_month = request.args.get("current_month")

    if not baseline_month or not current_month:
        if len(available_months) >= 2:
            baseline_month = available_months[-2]
            current_month = available_months[-1]
        elif len(available_months) == 1:
            baseline_month = available_months[0]
            current_month = available_months[0]
        else:
            baseline_month = template_context.get("base_month")
            current_month = template_context.get("curr_month")

    template_context["available_months"] = available_months
    template_context["baseline_month"] = baseline_month
    template_context["current_month"] = current_month
    template_context["active_page"] = "overview"

    return render_template("dashboard_overview.html", **template_context)
    
@app.get("/download-segments/<dataset_id>")
def download_segments(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_customer_segments_explained.csv")
    return send_processed_file_or_error(
        path,
        "Customer segments file not found for this dataset."
    )


@app.get("/download-drift-report/<dataset_id>")
def download_drift_report(dataset_id):
    drift_path = None
    for f in os.listdir(PROCESSED_DIR):
        if f.startswith(f"{dataset_id}_drift_report_") and f.endswith(".csv"):
            drift_path = os.path.join(PROCESSED_DIR, f)
            break

    if drift_path is None:
        return render_template("error.html", message="Drift report file not found for this dataset.")

    return send_file(drift_path, as_attachment=True)


@app.get("/download-priority-segments/<dataset_id>")
def download_priority_segments(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_priority_segments.csv")
    return send_processed_file_or_error(
        path,
        "Priority segments file not found for this dataset."
    )


@app.get("/download-strategy-simulation/<dataset_id>")
def download_strategy_simulation(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_strategy_simulation.csv")
    return send_processed_file_or_error(
        path,
        "Strategy simulation file not found for this dataset."
    )


@app.get("/download-product-volume/<dataset_id>")
def download_product_volume(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_volume.csv")
    return send_processed_file_or_error(
        path,
        "Product preference volume file not found for this dataset."
    )


@app.get("/download-product-revenue/<dataset_id>")
def download_product_revenue(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_revenue.csv")
    return send_processed_file_or_error(
        path,
        "Product preference revenue file not found for this dataset."
    )


@app.get("/download-product-avg-price/<dataset_id>")
def download_product_avg_price(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_avg_price.csv")
    return send_processed_file_or_error(
        path,
        "Product preference average price file not found for this dataset."
    )


@app.get("/download-drift-timeline/<dataset_id>")
def download_drift_timeline(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_drift_timeline.csv")
    return send_processed_file_or_error(
        path,
        "Drift timeline file not found for this dataset."
    )


@app.get("/download-forecast-summary/<dataset_id>")
def download_forecast_summary(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_forecast_summary.csv")
    return send_processed_file_or_error(
        path,
        "Forecast summary file not found for this dataset."
    )


@app.get("/download-elbow/<dataset_id>")
def download_elbow(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_elbow.csv")
    return send_processed_file_or_error(
        path,
        "Elbow method file not found for this dataset."
    )

@app.get("/download-best-strategies/<dataset_id>")
def download_best_strategies(dataset_id):
    path = os.path.join(PROCESSED_DIR, f"{dataset_id}_best_strategies.csv")
    return send_processed_file_or_error(
        path,
        "Best strategies file not found for this dataset."
    )

@app.get("/dashboard/<dataset_id>/drift")
def dashboard_drift(dataset_id):

    if not is_logged_in():
        return redirect(url_for("login"))

    template_context = build_dashboard_template_context(dataset_id)

    if template_context is None:
        return render_template("error.html", message="Results not found for this dataset.")

    template_context["active_page"] = "drift"

    return render_template("dashboard_drift.html", **template_context)

@app.get("/dashboard/<dataset_id>/strategy")
def dashboard_strategy(dataset_id):

    if not is_logged_in():
        return redirect(url_for("login"))

    template_context = build_dashboard_template_context(dataset_id)

    if template_context is None:
        return render_template("error.html", message="Results not found for this dataset.")

    template_context["active_page"] = "strategy"

    return render_template("dashboard_strategy.html", **template_context)


@app.get("/dashboard/<dataset_id>/products")
def dashboard_products(dataset_id):

    if not is_logged_in():
        return redirect(url_for("login"))

    template_context = build_dashboard_template_context(dataset_id)

    if template_context is None:
        return render_template("error.html", message="Results not found for this dataset.")

    template_context["active_page"] = "products"

    return render_template("dashboard_products.html", **template_context)

@app.get("/dashboard/<dataset_id>/timeline")
def dashboard_timeline(dataset_id):

    if not is_logged_in():
        return redirect(url_for("login"))

    template_context = build_dashboard_template_context(dataset_id)

    if template_context is None:
        return render_template("error.html", message="Results not found for this dataset.")

    template_context["active_page"] = "timeline"

    return render_template("dashboard_timeline.html", **template_context)

@app.get("/dashboard/<dataset_id>/model")
def dashboard_model(dataset_id):

    if not is_logged_in():
        return redirect(url_for("login"))

    template_context = build_dashboard_template_context(dataset_id)

    if template_context is None:
        return render_template("error.html", message="Results not found for this dataset.")

    template_context["active_page"] = "model"

    return render_template("dashboard_model.html", **template_context)

@app.get("/dashboard/<dataset_id>/data-guide")
def dashboard_data_guide(dataset_id):

    if not is_logged_in():
        return redirect(url_for("login"))

    template_context = build_dashboard_template_context(dataset_id)

    if template_context is None:
        return render_template("error.html", message="Results not found for this dataset.")

    template_context["active_page"] = "data_guide"

    return render_template("dashboard_data_guide.html", **template_context)

@app.post("/dashboard/<dataset_id>/custom-months")
def dashboard_custom_months(dataset_id):
    if not is_logged_in():
        return redirect(url_for("login"))

    baseline_month = request.form.get("baseline_month", "").strip()
    current_month = request.form.get("current_month", "").strip()

    if not baseline_month or not current_month:
        return render_template(
            "error.html",
            message="Please select both baseline month and current month."
        )

    if baseline_month == current_month:
        return render_template(
            "error.html",
            message="Baseline month and current month must be different."
        )

    if baseline_month > current_month:
        return render_template(
            "error.html",
            message="Baseline month must be earlier than current month."
        )

    with engine.begin() as conn:
        dataset_row = conn.execute(
            text("SELECT saved_path, filename FROM datasets WHERE dataset_id = :dataset_id"),
            {"dataset_id": dataset_id}
        ).mappings().first()

    if not dataset_row:
        return render_template(
            "error.html",
            message="Dataset record not found."
        )

    saved_path = dataset_row["saved_path"]

    if not saved_path or not os.path.exists(saved_path):
        return render_template(
            "error.html",
            message="Original uploaded dataset file is not available."
        )

    try:
        df = pd.read_csv(saved_path)
    except Exception:
        return render_template(
            "error.html",
            message="The original dataset could not be read again for custom month comparison."
        )

    cols = set(df.columns.astype(str))
    missing = sorted(list(REQUIRED_COLUMNS - cols))
    if missing:
        return render_template(
            "error.html",
            message=f"Required columns are missing in the original dataset: {', '.join(missing)}."
        )

    if "TotalPrice" not in df.columns:
        df["TotalPrice"] = df["Quantity"] * df["Price"]

    df = clean_dataset(df)
    df = filter_valid_products(df)

    if df.empty:
        return render_template(
            "error.html",
            message="The dataset became empty after cleaning."
        )

    df = add_month(df)

    available_months = sorted(df["month"].dropna().unique().tolist())

    if baseline_month not in available_months or current_month not in available_months:
        return render_template(
            "error.html",
            message="Selected months are not available in this dataset."
        )

    base = df[df["month"] == baseline_month].copy()
    curr = df[df["month"] == current_month].copy()

    if base.empty or curr.empty:
        return render_template(
            "error.html",
            message="One or both selected months do not contain enough transaction data."
        )

    base_sum = build_customer_summary(base)
    curr_sum = build_customer_summary(curr)

    if base_sum.empty or curr_sum.empty:
        return render_template(
            "error.html",
            message="The selected comparison months do not contain enough valid customer activity for analysis."
        )

    if len(base_sum) < 2 or len(curr_sum) < 2:
        return render_template(
            "error.html",
            message="Selected months do not contain enough customer records for comparison. At least 2 customers are required in each month."
        )

    try:
        scaler, model, cluster_to_label, base_seg = fit_kmeans_on_baseline(base_sum, k=5)
        curr_seg = apply_kmeans(curr_sum, scaler, model, cluster_to_label)
        drift, score = compare_drift(base_seg, curr_seg)
        priority_df = build_priority_segment_table(drift)
        simulation_df = simulate_counterfactual_strategies(drift, STRATEGY_LIBRARY)
        best_strategy_df = get_best_strategies(simulation_df)
        product_drift_score, product_drift_df = compute_product_drift(base, curr)
        segment_shift_df = segment_product_shift(base, curr, base_seg, curr_seg)
        segment_shift_df = clean_segment_shift_table(segment_shift_df)

    except Exception as e:
        return render_template(
            "error.html",
            message=f"Custom month comparison could not be completed: {str(e)}"
        )

    base_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_baseline_{baseline_month}_segments.csv")
    curr_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_current_{current_month}_segments.csv")
    drift_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_drift_report_{baseline_month}_vs_{current_month}.csv")
    priority_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_priority_segments.csv")
    simulation_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_strategy_simulation.csv")
    best_strategy_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_best_strategies.csv")

    base_seg.to_csv(base_path, index=False)
    curr_seg.to_csv(curr_path, index=False)
    drift.to_csv(drift_path, index=False)
    priority_df.to_csv(priority_path, index=False)
    simulation_df.to_csv(simulation_path, index=False)
    best_strategy_df.to_csv(best_strategy_path, index=False)
    product_drift_path = os.path.join(
        PROCESSED_DIR,
        f"{dataset_id}_product_drift_{baseline_month}_vs_{current_month}.csv"
    )
    product_drift_df.to_csv(product_drift_path, index=False)

    segment_shift_path = os.path.join(
        PROCESSED_DIR,
        f"{dataset_id}_segment_product_shift_{baseline_month}_vs_{current_month}.csv"
    )
    segment_shift_df.to_csv(segment_shift_path, index=False)

    return redirect(
    url_for(
        "dashboard",
        dataset_id=dataset_id,
        baseline_month=baseline_month,
        current_month=current_month
    )
)

@app.get("/new-analysis")
def new_analysis():
    if not is_logged_in():
        return redirect(url_for("login"))

    flash("You can upload a new dataset to start a fresh analysis.", "info")
    return redirect(url_for("home"))

# -------------------------
# Download Files
# -------------------------
@app.get("/download/<dataset_id>/<kind>")
def download(dataset_id, kind):
    if not is_logged_in():
        return redirect(url_for("login"))

    mapping = {
        "segments": os.path.join(PROCESSED_DIR, f"{dataset_id}_kmeans_segments.csv"),
        "elbow": os.path.join(PROCESSED_DIR, f"{dataset_id}_elbow.csv"),
        "product_preferences_volume": os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_volume.csv"),
        "product_preferences_revenue": os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_revenue.csv"),
        "product_preferences_avg_price": os.path.join(PROCESSED_DIR, f"{dataset_id}_segment_product_preferences_avg_price.csv"),
        "strategy_simulation": os.path.join(PROCESSED_DIR, f"{dataset_id}_strategy_simulation.csv"),
        "best_strategies": os.path.join(PROCESSED_DIR, f"{dataset_id}_best_strategies.csv"),
        "priority_segments": os.path.join(PROCESSED_DIR, f"{dataset_id}_priority_segments.csv"),
        "drift_timeline": os.path.join(PROCESSED_DIR, f"{dataset_id}_drift_timeline.csv"),
        "forecast_summary": os.path.join(PROCESSED_DIR, f"{dataset_id}_forecast_summary.csv")
    }

    if kind == "drift":
        for f in os.listdir(PROCESSED_DIR):
            if f.startswith(f"{dataset_id}_drift_report_") and f.endswith(".csv"):
                mapping["drift"] = os.path.join(PROCESSED_DIR, f)
                break

    if kind not in mapping or not os.path.exists(mapping[kind]):
        return render_template(
            "error.html",
            message="The requested download file is not available. It may not have been generated successfully for this dataset."
        )

    return send_file(mapping[kind], as_attachment=True)


@app.get("/download-business-report/<dataset_id>")
def download_business_report(dataset_id):

    if not is_logged_in():
        return redirect(url_for("login"))

    report_payload = build_pdf_report_payload(dataset_id)

    if report_payload is None:
        return render_template(
            "error.html",
            message="The business report could not be generated because the required analysis data is not available."
        )
    context = load_dataset_analysis_context(dataset_id)

    charts = generate_report_charts(dataset_id, context)
    report_payload["charts"] = charts

    output_path = os.path.join(PROCESSED_DIR, f"{dataset_id}_business_report.pdf")

    generate_business_report_pdf(output_path, report_payload)

    return send_file(output_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
