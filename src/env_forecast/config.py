"""Configuration objects for the environmental rolling-origin forecasting harness."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# R = case-rate history, E = environmental features, M = media features; a set is any combination.
FEATURE_SETS = ("R", "E", "RE", "M", "EM", "RM", "REM")


def feature_parts(feature_set: str) -> frozenset[str]:
    """Input kinds in a feature set: a subset of {"R", "E", "M"} (e.g. "REM" -> all three)."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; use {FEATURE_SETS}.")
    return frozenset(feature_set)


@dataclass(frozen=True)
class FeatureBlock:
    """
    A family of environmental columns that share one publication delay.

    At forecast origin t, column `c` is only known for months <= t - availability_lag.
    Lag k produces the feature c[t - availability_lag - k]; a rolling mean of width w
    averages the w most recent available months ending at t - availability_lag.

    With forecast_fill="ets", the gap between the last available month and t - fill_lag is
    filled by an additive Holt-Winters forecast fitted on the last `fill_window` available
    months, separately for every row's own information set; lags and rolling means are then
    taken relative to t - fill_lag on the filled series.
    """

    columns: tuple[str, ...]
    availability_lag: int = 1
    lags: tuple[int, ...] = (0,)
    rolling_means: tuple[int, ...] = ()
    forecast_fill: str | None = None
    fill_lag: int = 1
    fill_window: int = 72


@dataclass(frozen=True)
class MediaSpec:
    """
    News and social-media columns, joined to each county's panel by month.

    `families` work like environmental families (columns, availability_lag, lags, rolling_means). Months
    from `start` (default: the first month with any media record) with no record are filled at load time:
    `zero_fill` columns (counts) become 0, every other media column carries its last value forward (causal).
    `log1p` columns are log-transformed after filling. Months before `start` stay missing.
    """

    path: str = "data/interim/Media_per_county.csv"
    county_col: str = "County"
    date_col: str = "year_month"
    families: dict[str, FeatureBlock] = field(default_factory=dict)
    zero_fill: tuple[str, ...] = ()
    log1p: tuple[str, ...] = ()
    start: str | None = None

    @property
    def columns(self) -> list[str]:
        return [col for block in self.families.values() for col in block.columns]


@dataclass(frozen=True)
class RateSpec:
    """Case-rate history features; availability_lag is the case reporting delay in months."""

    availability_lag: int = 1
    lags: tuple[int, ...] = tuple(range(12))
    seasonal_lag: bool = True


@dataclass(frozen=True)
class HarnessConfig:
    """
    Every setting that defines an experiment.

    Training window: with expanding_window=False, each forecast trains on the `window_months` most
    recent training rows (rolling). With expanding_window=True it trains on every row available.
    `train_start`, if set, is the first month a model may train on (tabular rows are pseudo-origins
    from that month, SARIMA series start there); earlier months only supply lagged inputs.

    Evaluation is target-based: each month in [eval_start, eval_end] is forecast at every
    horizon h from origin = target - h, so all horizons, models and feature sets are scored
    on identical target months. Targets before `test_start` are the "validation" period (used
    for model and feature selection); targets on or after it are the "test" period and must
    not be used for any selection.
    """

    name: str = "env_experiment"
    data_path: str = "data/processed/env_vf_aggregate/aggregate_all_counties_2001_2024.csv"
    counties: tuple[str, ...] = ()
    target_col: str = "rate_per_100k"
    county_col: str = "County"
    date_col: str = "Year-Month"
    panel_start: str | None = None
    panel_end: str | None = None
    window_months: int = 120
    expanding_window: bool = False
    train_start: str | None = None
    min_train_rows: int = 36
    horizons: tuple[int, ...] = (1, 3, 6)
    eval_start: str = "2017-01"
    eval_end: str = "2024-12"
    eval_step: int = 1
    test_start: str | None = "2021-01"
    rate: RateSpec = RateSpec()
    env_families: dict[str, FeatureBlock] = field(default_factory=dict)
    media: MediaSpec | None = None
    calendar: bool = True
    ffill_limit: int | None = None
    models: tuple[str, ...] = ("seasonal_naive", "linear")
    model_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    feature_sets: tuple[str, ...] = ("R", "E", "RE")
    reference_model: str = "seasonal_naive"
    contrasts: tuple[tuple[str, str], ...] = (("RE", "E"), ("RE", "R"))
    seed: int = 42
    output_dir: str = "results/env"
    importance_draws: int = 0  # > 0: permutation importance with this many draws per forecast (importance.py)

    def __post_init__(self) -> None:
        if self.window_months < 1 or any(h < 1 for h in self.horizons) or self.eval_step < 1:
            raise ValueError("window_months, eval_step and every horizon must be positive.")
        if self.importance_draws < 0:
            raise ValueError("importance_draws must be >= 0.")
        if self.rate.availability_lag < 0 or any(k < 0 for k in self.rate.lags):
            raise ValueError("Rate availability lag and lags must be non-negative.")
        unknown = set(self.feature_sets) - set(FEATURE_SETS)
        if unknown:
            raise ValueError(f"Unknown feature sets {unknown}; use {FEATURE_SETS}.")
        if self.media is None and any("M" in fs for fs in self.feature_sets):
            raise ValueError("Feature sets with M need a `media` section in the config.")
        media_families = self.media.families if self.media else {}
        shared = set(self.env_families) & set(media_families)
        if shared:
            raise ValueError(f"Group name(s) {sorted(shared)} used for both environmental and media groups.")
        if self.train_start is not None:
            pd.Period(self.train_start, "M")  # validates the format
        seen: set[str] = set()
        for family, block in {**self.env_families, **media_families}.items():
            if block.availability_lag < 0 or any(k < 0 for k in block.lags) or any(w < 1 for w in block.rolling_means):
                raise ValueError(f"Invalid lags in environmental family {family!r}.")
            if block.forecast_fill not in (None, "ets") or (block.forecast_fill and not 0 <= block.fill_lag < block.availability_lag):
                raise ValueError(f"Family {family!r}: forecast_fill must be None or 'ets' with 0 <= fill_lag < availability_lag.")
            overlap = seen.intersection(block.columns)
            if overlap or self.target_col in block.columns:
                raise ValueError(f"Column(s) {overlap or self.target_col} appear in more than one block.")
            seen.update(block.columns)

    @property
    def env_columns(self) -> list[str]:
        """All environmental source columns, in family order."""
        return [col for block in self.env_families.values() for col in block.columns]

    @property
    def env_cutoffs(self) -> dict[str, int]:
        """Publication delay (months) for every environmental source column."""
        return {col: block.availability_lag for block in self.env_families.values() for col in block.columns}

    @property
    def media_columns(self) -> list[str]:
        return self.media.columns if self.media else []

    @property
    def media_cutoffs(self) -> dict[str, int]:
        """Publication delay (months) for every media column."""
        families = self.media.families if self.media else {}
        return {col: block.availability_lag for block in families.values() for col in block.columns}

    @property
    def feature_cutoffs(self) -> dict[str, int]:
        """Publication delay of every non-target source column (environmental and media)."""
        return {**self.env_cutoffs, **self.media_cutoffs}

    def window_first(self, last: pd.Period) -> pd.Period | None:
        """
        First training month for a window ending at `last` (None = from the start of the data).

        Rolling: last - window_months + 1. Expanding: unbounded. Either way never before train_start.
        """
        first = None if self.expanding_window else last - self.window_months + 1
        if self.train_start is not None:
            start = pd.Period(self.train_start, "M")
            first = start if first is None else max(first, start)
        return first

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        """Stable short hash of the full configuration, used in the experiment id."""
        settings = self.to_dict()
        if settings["eval_step"] == 1:
            del settings["eval_step"]  # keeps ids of configs written before eval_step existed
        if settings["importance_draws"] == 0:
            del settings["importance_draws"]  # likewise for importance_draws
        for key, default in (("expanding_window", False), ("train_start", None), ("media", None)):
            if settings[key] == default:
                del settings[key]  # added later; defaults keep earlier ids (including the frozen run)
        # hashed under its pre-rename key, so ids of earlier runs (including the frozen test run) still match
        settings["confirmation_start"] = settings.pop("test_start")
        payload = json.dumps(settings, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:8]

    @property
    def experiment_id(self) -> str:
        return f"{self.name}_{self.config_hash()}"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HarnessConfig":
        raw = dict(raw)
        raw.pop("_comment", None)
        if "confirmation_start" in raw:  # pre-rename name of test_start
            raw["test_start"] = raw.pop("confirmation_start")
        if "rate" in raw:
            rate = dict(raw["rate"])
            rate["lags"] = tuple(rate.get("lags", RateSpec.lags))
            raw["rate"] = RateSpec(**rate)
        if "env_families" in raw:
            raw["env_families"] = _blocks(raw["env_families"])
        if raw.get("media") is not None:
            media = dict(raw["media"])
            media["families"] = _blocks(media.get("families", {}))
            for key in ("zero_fill", "log1p"):
                media[key] = tuple(media.get(key, ()))
            raw["media"] = MediaSpec(**media)
        for key in ("counties", "horizons", "models", "feature_sets"):
            if key in raw:
                raw[key] = tuple(raw[key])
        if "contrasts" in raw:
            raw["contrasts"] = tuple(tuple(pair) for pair in raw["contrasts"])
        return cls(**raw)

    @classmethod
    def from_json(cls, path: str | Path) -> "HarnessConfig":
        return cls.from_dict(load_config_dict(path))


def _blocks(raw: dict[str, Any]) -> dict[str, FeatureBlock]:
    """FeatureBlocks from their JSON form; a None value drops the group."""
    return {
        name: FeatureBlock(
            columns=tuple(block["columns"]),
            availability_lag=block.get("availability_lag", 1),
            lags=tuple(block.get("lags", (0,))),
            rolling_means=tuple(block.get("rolling_means", ())),
            forecast_fill=block.get("forecast_fill"),
            fill_lag=block.get("fill_lag", 1),
            fill_window=block.get("fill_window", 72),
        )
        for name, block in raw.items()
        if block is not None
    }


def merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base; nested dicts merge, a None value removes the key."""
    merged = dict(base)
    for key, value in override.items():
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config_dict(path: str | Path) -> dict[str, Any]:
    """Read a JSON config; `"extends": "<relative path>"` inherits from another config file first."""
    path = Path(path)
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    parent = raw.pop("extends", None)
    raw.pop("_comment", None)
    return merge_config(load_config_dict(path.parent / parent), raw) if parent else raw
