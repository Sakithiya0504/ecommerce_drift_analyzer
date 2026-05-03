import pandas as pd

from app import compute_drift_forecast


def test_compute_drift_forecast_with_enough_points():
    timeline_df = pd.DataFrame({
        "period_label": ["2010-01→2010-02", "2010-02→2010-03", "2010-03→2010-04"],
        "drift_score": [10.0, 15.0, 20.0]
    })

    result = compute_drift_forecast(timeline_df)

    assert isinstance(result, dict)
    assert "forecast_available" in result
    assert "predicted_drift" in result
    assert "forecast_risk" in result
    assert result["forecast_available"] is True
    assert result["predicted_drift"] is not None


def test_compute_drift_forecast_with_insufficient_points():
    timeline_df = pd.DataFrame({
        "period_label": ["2010-01→2010-02"],
        "drift_score": [12.0]
    })

    result = compute_drift_forecast(timeline_df)

    assert isinstance(result, dict)
    assert result["forecast_available"] is False


def test_compute_drift_forecast_with_empty_timeline():
    timeline_df = pd.DataFrame(columns=["period_label", "drift_score"])

    result = compute_drift_forecast(timeline_df)

    assert isinstance(result, dict)
    assert result["forecast_available"] is False


def test_compute_drift_forecast_handles_flat_trend():
    timeline_df = pd.DataFrame({
        "period_label": ["2010-01→2010-02", "2010-02→2010-03", "2010-03→2010-04"],
        "drift_score": [10.0, 10.0, 10.0]
    })

    result = compute_drift_forecast(timeline_df)

    assert result["forecast_available"] is True
    assert result["predicted_drift"] is not None
    assert result["predicted_drift"] >= 0