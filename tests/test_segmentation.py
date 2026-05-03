import pandas as pd

from app import kmeans_segment_customers, fit_kmeans_on_baseline, apply_kmeans


def test_kmeans_segment_customers_returns_segment_column():
    summary_df = pd.DataFrame({
        "Customer ID": ["C1", "C2", "C3", "C4", "C5"],
        "recency": [5, 10, 20, 30, 40],
        "frequency": [10, 8, 6, 4, 2],
        "monetary": [500, 400, 300, 200, 100],
        "last_purchase_date": pd.to_datetime([
            "2010-01-10", "2010-01-11", "2010-01-12", "2010-01-13", "2010-01-14"
        ])
    })

    out = kmeans_segment_customers(summary_df, k=3)

    assert "segment" in out.columns
    assert "cluster" in out.columns
    assert len(out) == 5


def test_fit_kmeans_on_baseline_returns_expected_outputs():
    summary_df = pd.DataFrame({
        "Customer ID": ["C1", "C2", "C3", "C4"],
        "recency": [5, 15, 25, 35],
        "frequency": [12, 9, 6, 3],
        "monetary": [600, 450, 250, 120],
        "last_purchase_date": pd.to_datetime([
            "2010-01-10", "2010-01-11", "2010-01-12", "2010-01-13"
        ])
    })

    scaler, model, cluster_to_label, baseline_segmented = fit_kmeans_on_baseline(summary_df, k=3)

    assert scaler is not None
    assert model is not None
    assert isinstance(cluster_to_label, dict)
    assert "segment" in baseline_segmented.columns
    assert "cluster" in baseline_segmented.columns


def test_apply_kmeans_adds_segments_to_current_summary():
    base_df = pd.DataFrame({
        "Customer ID": ["C1", "C2", "C3", "C4"],
        "recency": [5, 15, 25, 35],
        "frequency": [12, 9, 6, 3],
        "monetary": [600, 450, 250, 120],
        "last_purchase_date": pd.to_datetime([
            "2010-01-10", "2010-01-11", "2010-01-12", "2010-01-13"
        ])
    })

    current_df = pd.DataFrame({
        "Customer ID": ["C5", "C6"],
        "recency": [8, 28],
        "frequency": [10, 4],
        "monetary": [550, 150],
        "last_purchase_date": pd.to_datetime(["2010-02-10", "2010-02-11"])
    })

    scaler, model, cluster_to_label, _ = fit_kmeans_on_baseline(base_df, k=3)
    out = apply_kmeans(current_df, scaler, model, cluster_to_label)

    assert "segment" in out.columns
    assert "cluster" in out.columns
    assert len(out) == 2