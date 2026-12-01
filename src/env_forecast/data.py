"""Panel loading and origin-specific information masking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_validation import validate_data

from .config import HarnessConfig


def panel_from_frame(raw: pd.DataFrame, config: HarnessConfig, media: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """
    Split a long county-month table into one monthly frame per county.

    With `config.media`, the media table (`media`, long county-month form) is joined by month and
    filled as described in MediaSpec; the fills are causal (zeros, or the last earlier value).

    Frames are indexed by a monthly PeriodIndex and hold only the target and the configured
    environmental columns. No imputation happens here except an optional *causal* forward
    fill of environmental columns (each month is filled only from earlier months), which
    cannot leak future information. The target is never filled.
    """
    raw = raw.copy()
    raw[config.date_col] = pd.to_datetime(raw[config.date_col])
    columns = [config.target_col, *config.env_columns]
    validate_data(raw, [config.county_col, config.date_col, *columns], config.county_col, config.date_col)

    counties = config.counties or tuple(sorted(raw[config.county_col].unique()))
    missing = set(counties) - set(raw[config.county_col])
    if missing:
        raise ValueError(f"Counties not found in data: {sorted(missing)}")

    if config.media is not None and media is None:
        raise ValueError("config.media is set but no media table was given.")
    panel = {}
    for county in counties:
        frame = raw.loc[raw[config.county_col] == county].sort_values(config.date_col)
        frame = frame.set_index(pd.PeriodIndex(frame[config.date_col], freq="M"))[columns].astype(float)
        frame.index.name = "month"
        frame = frame.loc[config.panel_start:config.panel_end]
        if config.ffill_limit:
            frame[config.env_columns] = frame[config.env_columns].ffill(limit=config.ffill_limit)
        if config.media is not None:
            frame = frame.join(media_frame(media, county, frame.index, config))
        panel[county] = frame
    return panel


def media_frame(media: pd.DataFrame, county: str, index: pd.PeriodIndex, config: HarnessConfig) -> pd.DataFrame:
    """One county's media columns on `index`, filled causally from the coverage start (see MediaSpec)."""
    spec = config.media
    rows = media.loc[media[spec.county_col] == county]
    if rows.empty:
        raise ValueError(f"County {county!r} not found in the media table {spec.path}.")
    rows = rows.set_index(pd.PeriodIndex(pd.to_datetime(rows[spec.date_col]), freq="M"))
    if rows.index.duplicated().any():
        raise ValueError(f"Duplicate months for {county!r} in the media table.")
    out = rows[spec.columns].astype(float).reindex(index)
    start = pd.Period(spec.start, "M") if spec.start else rows.index.min()
    covered = out.index >= start
    zero = [c for c in spec.columns if c in spec.zero_fill]
    carry = [c for c in spec.columns if c not in spec.zero_fill]
    out.loc[covered, zero] = out.loc[covered, zero].fillna(0.0)
    out.loc[covered, carry] = out.loc[covered, carry].ffill()
    for col in spec.log1p:
        out[col] = np.log1p(out[col].clip(lower=0))
    return out


def load_panel(config: HarnessConfig, project_root: str | Path = ".") -> dict[str, pd.DataFrame]:
    """Read `config.data_path` (relative to project_root unless absolute) into a county panel."""
    def resolve(name: str) -> Path:
        path = Path(name)
        return path if path.is_absolute() else Path(project_root) / path

    media = pd.read_csv(resolve(config.media.path)) if config.media is not None else None
    return panel_from_frame(pd.read_csv(resolve(config.data_path)), config, media)


def mask_history(frame: pd.DataFrame, origin: pd.Period, config: HarnessConfig) -> pd.DataFrame:
    """
    Return the information set available at the end of `origin`.

    Rows after the origin are removed. The target is blanked for months later than
    origin - rate availability lag, and each environmental or media column for months later than
    origin - its group's availability lag. Models only ever receive this masked frame
    (or features built from it), so they cannot read unpublished values.
    """
    history = frame.loc[:origin, [config.target_col, *config.env_columns, *config.media_columns]].copy()
    history.loc[history.index > origin - config.rate.availability_lag, config.target_col] = np.nan
    for col, lag in config.feature_cutoffs.items():
        history.loc[history.index > origin - lag, col] = np.nan
    return history
