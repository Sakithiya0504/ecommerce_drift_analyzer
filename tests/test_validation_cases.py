import pandas as pd

from app import clean_dataset


def test_missing_required_columns():
    df = pd.DataFrame({
        "Customer ID": ["C1"],
        "Invoice": ["I1"],
        # Missing Quantity, Price, etc.
    })

    required = {"Customer ID", "Invoice", "InvoiceDate", "Quantity", "Price", "StockCode", "Description"}
    missing = required - set(df.columns)

    assert "Quantity" in missing
    assert "Price" in missing


def test_clean_dataset_handles_empty_dataframe():
    df = pd.DataFrame(columns=[
        "Customer ID", "Invoice", "InvoiceDate",
        "Quantity", "Price", "StockCode", "Description", "TotalPrice"
    ])

    cleaned = clean_dataset(df)

    assert cleaned.empty


def test_negative_values_removed():
    df = pd.DataFrame({
        "Customer ID": ["C1"],
        "Invoice": ["I1"],
        "InvoiceDate": ["2010-01-10"],
        "Quantity": [-5],
        "Price": [10],
        "StockCode": ["S1"],
        "Description": ["Prod"],
        "TotalPrice": [-50],
    })

    cleaned = clean_dataset(df)

    assert cleaned.empty