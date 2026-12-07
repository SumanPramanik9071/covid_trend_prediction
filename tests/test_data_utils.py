from pathlib import Path

import pandas as pd

from src.data_utils import load_case_series


def test_load_daily_case_series(tmp_path: Path):
    csv_path = tmp_path / "cases.csv"
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    pd.DataFrame({"date": dates, "new_cases": range(100)}).to_csv(csv_path, index=False)
    result, location = load_case_series(csv_path)
    assert len(result) == 100
    assert location == "Uploaded dataset"
    assert "cases_7day_avg" in result.columns
    assert result["new_cases"].ge(0).all()


def test_load_cumulative_cases(tmp_path: Path):
    csv_path = tmp_path / "cumulative.csv"
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    pd.DataFrame({"date": dates, "total_cases": range(100, 200)}).to_csv(csv_path, index=False)
    result, _ = load_case_series(csv_path)
    assert result["new_cases"].ge(0).all()
    assert len(result) == 100
