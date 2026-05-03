import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pandas as pd

from app import clean_dataset, add_month, build_customer_summary


def test_clean_dataset_removes_invalid_rows():
    df = pd.DataFrame({
        "Customer ID": ["C001", None, "C003", "C004"],
        "Invoice": ["I001", "I002", "I003", "I004"],
        "InvoiceDate": ["2010-01-10", "2010-01-11", "invalid-date", "2010-01-12"],
        "Quantity": [2, 1, 3, -1],
        "Price": [10.0, 20.0, 15.0, 12.0],
        "StockCode": ["S001", "S002", "S003", "S004"],
        "Description": ["Prod A", "Prod B", "Prod C", "Prod D"],
        "TotalPrice": [20.0, 20.0, 45.0, -12.0],
    })

    cleaned = clean_dataset(df)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["Customer ID"] == "C001"


def test_add_month_creates_month_column():
    df = pd.DataFrame({
        "InvoiceDate": ["2010-01-10", "2010-02-15", "2010-02-20"]
    })

    out = add_month(df)

    assert "month" in out.columns
    assert out["month"].tolist() == ["2010-01", "2010-02", "2010-02"]


def test_build_customer_summary_computes_rfm():
    df = pd.DataFrame({
        "Customer ID": ["C001", "C001", "C002"],
        "Invoice": ["I001", "I002", "I003"],
        "InvoiceDate": pd.to_datetime(["2010-01-10", "2010-01-15", "2010-01-20"]),
        "TotalPrice": [100.0, 50.0, 200.0],
    })

    summary = build_customer_summary(df)

    assert len(summary) == 2

    c1 = summary[summary["Customer ID"] == "C001"].iloc[0]
    c2 = summary[summary["Customer ID"] == "C002"].iloc[0]

    assert c1["frequency"] == 2
    assert c1["monetary"] == 150.0
    assert c2["frequency"] == 1
    assert c2["monetary"] == 200.0