import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pandas as pd

from app import compute_product_drift, segment_product_shift


def test_compute_product_drift_returns_expected_columns():
    base_df = pd.DataFrame({
        "Description": ["Prod A", "Prod B"],
        "TotalPrice": [100.0, 50.0],
    })

    curr_df = pd.DataFrame({
        "Description": ["Prod A", "Prod B"],
        "TotalPrice": [50.0, 100.0],
    })

    score, drift_df = compute_product_drift(base_df, curr_df)

    assert isinstance(score, float)
    assert not drift_df.empty
    assert set(["product", "baseline_pct", "current_pct", "change"]).issubset(drift_df.columns)


def test_segment_product_shift_handles_no_dominant_product_safely():
    base_df = pd.DataFrame({
        "Customer ID": ["C001"],
        "Description": ["Prod A"],
        "TotalPrice": [100.0],
    })

    curr_df = pd.DataFrame({
        "Customer ID": ["C001"],
        "Description": ["Prod A"],
        "TotalPrice": [100.0],
    })

    base_seg = pd.DataFrame({
        "Customer ID": ["C001"],
        "segment": ["Regular"],
    })

    curr_seg = pd.DataFrame({
        "Customer ID": ["C001"],
        "segment": ["Regular"],
    })

    out = segment_product_shift(base_df, curr_df, base_seg, curr_seg)

    assert "changed" in out.columns
    assert out.iloc[0]["changed"] in [True, False]