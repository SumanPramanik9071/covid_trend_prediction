from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DATE_CANDIDATES = ("date", "Date", "day", "Day")
CASE_CANDIDATES = ("new_cases", "daily_cases", "cases", "confirmed_cases", "new_confirmed_cases")
CUMULATIVE_CANDIDATES = ("total_cases", "cumulative_cases", "confirmed_total")


def _first_existing(columns: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def load_case_series(
    csv_path: str | Path,
    country: Optional[str] = None,
    min_rows: int = 90,
) -> tuple[pd.DataFrame, str]:
    """Load, validate, and daily-normalize a COVID case CSV.

    Accepted columns include `date` + `new_cases`; an optional `location`
    column supports OWID-style multi-country files. If only cumulative cases
    are available, daily cases are derived by differencing the cumulative count.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError("The input CSV is empty.")

    if "location" in frame.columns:
        locations = sorted(frame["location"].dropna().astype(str).unique().tolist())
        if country:
            matching = frame[frame["location"].astype(str).str.casefold() == country.casefold()]
            if matching.empty:
                raise ValueError(
                    f"Country/location '{country}' was not found. Available examples: {', '.join(locations[:10])}"
                )
            frame = matching.copy()
            location_name = country
        else:
            if len(locations) > 1:
                raise ValueError(
                    "This CSV contains multiple locations. Pass a country/location name with --country, "
                    "or upload a file containing one location."
                )
            location_name = locations[0] if locations else "Unknown location"
    else:
        location_name = country or "Uploaded dataset"

    date_col = _first_existing(list(frame.columns), DATE_CANDIDATES)
    if not date_col:
        raise ValueError("Missing date column. Expected a column named 'date'.")

    cases_col = _first_existing(list(frame.columns), CASE_CANDIDATES)
    cumulative_col = _first_existing(list(frame.columns), CUMULATIVE_CANDIDATES)
    if not cases_col and not cumulative_col:
        raise ValueError(
            "Missing case-count column. Expected 'new_cases' (daily counts) or 'total_cases' (cumulative counts)."
        )

    frame = frame[[date_col, *( [cases_col] if cases_col else [cumulative_col] )]].copy()
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame = frame.dropna(subset=[date_col]).sort_values(date_col)

    value_col = cases_col or cumulative_col
    frame[value_col] = pd.to_numeric(frame[value_col], errors="coerce")
    frame = frame.dropna(subset=[value_col])
    if frame.empty:
        raise ValueError("No valid dates and case counts were found in the CSV.")

    # Aggregate duplicate dates before converting to a continuous daily series.
    frame = frame.groupby(date_col, as_index=False)[value_col].sum().sort_values(date_col)
    if cases_col:
        daily = frame.set_index(date_col)[value_col].astype(float)
    else:
        cumulative = frame.set_index(date_col)[value_col].astype(float)
        daily = cumulative.diff().fillna(cumulative.iloc[0])

    # Corrected reports can create negative daily deltas. They are treated as
    # missing values and interpolated; the model never learns negative counts.
    daily = daily.mask(daily < 0, np.nan)
    daily = daily[~daily.index.duplicated(keep="last")]
    full_dates = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_dates).interpolate(method="time").ffill().bfill().clip(lower=0)

    result = pd.DataFrame({
        "date": full_dates,
        "new_cases": daily.to_numpy(dtype=float),
    })
    result["cases_7day_avg"] = result["new_cases"].rolling(window=7, min_periods=1).mean()

    if len(result) < min_rows:
        raise ValueError(
            f"At least {min_rows} daily observations are required; found {len(result)}."
        )
    return result, location_name
