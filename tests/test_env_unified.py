"""Expanding window, training start, media inputs and the random forest (the unified study's additions)."""

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import FAST_MODEL_PARAMS, MONTHS, decode_month, encoded_panel, make_config, random_panel
from src.env_forecast import FeatureBlock, HarnessConfig, MediaSpec, build_design, build_models, mask_history, run_panel
from src.env_forecast.data import media_frame, panel_from_frame
from src.env_forecast.harness import training_rows
from src.env_forecast.importance import importance_groups
from src.env_forecast.lstm import monthly_inputs

ROOT = Path(__file__).resolve().parents[1]
MEDIA = MediaSpec(families={"news": FeatureBlock(("m1",), availability_lag=0, lags=(0, 1, 2))})


def media_config(**overrides):
    settings = dict(media=MEDIA, feature_sets=("R", "E", "RE", "M", "EM", "RM", "REM"))
    settings.update(overrides)
    return make_config(**settings)


def with_media(panel, values=None):
    """Add a media column m1; by default it encodes its own month (column 6), like the other encoded columns."""
    out = {}
    for county, frame in panel.items():
        frame = frame.copy()
        frame["m1"] = 6 * 100_000 + np.arange(len(frame)) if values is None else values
        out[county] = frame
    return out


def test_frozen_config_keeps_its_experiment_id():
    assert HarnessConfig.from_json(ROOT / "configs" / "env_main_tuned.json").experiment_id == "env_main_tuned_753eb46c"


def test_window_first_rolling_expanding_and_train_start():
    last = pd.Period("2016-06", "M")
    assert make_config(window_months=48).window_first(last) == pd.Period("2012-07", "M")
    assert make_config(expanding_window=True).window_first(last) is None
    assert make_config(expanding_window=True, train_start="2012-01").window_first(last) == pd.Period("2012-01", "M")
    assert make_config(window_months=120, train_start="2012-01").window_first(last) == pd.Period("2012-01", "M")
    assert make_config(window_months=12, train_start="2012-01").window_first(last) == pd.Period("2015-07", "M")


@pytest.mark.parametrize("horizon", [1, 6])
def test_expanding_window_starts_at_train_start_and_grows(horizon):
    config = make_config(expanding_window=True, train_start="2012-01")
    frame = encoded_panel()["A"]
    sizes = []
    for origin in (pd.Period("2016-12", "M"), pd.Period("2020-12", "M")):
        history = mask_history(frame, origin, config)
        rows = training_rows(build_design(history, horizon, config), origin, horizon, config)
        assert rows.min() == pd.Period("2012-01", "M")
        assert rows.max() == origin - config.rate.availability_lag - horizon
        sizes.append(len(rows))
    assert sizes[1] == sizes[0] + 48


def test_sarima_window_follows_train_start():
    config = make_config(expanding_window=True, train_start="2012-01", models=("sarima",),
                         eval_start="2017-01", eval_end="2017-01", horizons=(1,))
    panel = random_panel()
    base = run_panel(panel, config, build_models(config))
    early = {c: f.copy() for c, f in panel.items()}
    for frame in early.values():
        frame.loc[:"2011-12", "rate"] *= 5  # before train_start: must not matter
    assert np.allclose(run_panel(early, config, build_models(config)).predicted_rate, base.predicted_rate)
    late = {c: f.copy() for c, f in panel.items()}
    for frame in late.values():
        frame.loc["2012-01":"2015-12", "rate"] *= 5
    assert not np.allclose(run_panel(late, config, build_models(config)).predicted_rate, base.predicted_rate)


def test_feature_sets_combine_rate_environment_and_media():
    config = media_config()
    design = build_design(with_media(encoded_panel())["A"].loc[:"2018-06"], 3, config)
    kinds = {fs: {("rate" if c.startswith("rate_") else "media" if c.startswith("m1_") else
                   "calendar" if c.startswith("target_month") else "env") for c in cols}
             for fs, cols in design.feature_sets.items()}
    assert kinds["R"] == {"rate", "calendar"} and kinds["E"] == {"env", "calendar"}
    assert kinds["M"] == {"media", "calendar"} and kinds["EM"] == {"env", "media", "calendar"}
    assert kinds["RM"] == {"rate", "media", "calendar"} and kinds["REM"] == {"rate", "env", "media", "calendar"}
    plain = build_design(encoded_panel()["A"].loc[:"2018-06"], 3, make_config())
    for fs in ("R", "E", "RE"):  # adding media never changes the environmental study's designs
        assert design.feature_sets[fs] == plain.feature_sets[fs]


def test_media_features_read_the_intended_month_with_no_delay():
    config = media_config()
    origin = pd.Period("2018-06", "M")
    history = mask_history(with_media(encoded_panel())["A"], origin, config)
    assert decode_month(history["m1"].dropna().iloc[-1]) == origin  # delay 0: the origin month is known
    X = build_design(history, 3, config).X
    for k in (0, 1, 2):
        assert decode_month(X.at[origin, f"m1_lag{k}"]) == origin - k


def test_media_after_the_origin_never_changes_predictions():
    config = media_config(models=("linear", "random_forest", "xgboost", "lstm"), model_params=FAST_MODEL_PARAMS,
                          eval_start="2018-06", eval_end="2018-06", horizons=(3,), feature_sets=("M", "REM"))
    panel = with_media(random_panel(), values=None)
    panel = {c: f.assign(m1=np.random.default_rng(1).gamma(2.0, 1.0, len(f))) for c, f in panel.items()}
    base = run_panel(panel, config, build_models(config))
    origin = pd.Period("2018-03", "M")
    changed = {c: f.copy() for c, f in panel.items()}
    for frame in changed.values():
        frame.loc[origin + 1:, ["m1", "rate", "w1", "w2", "f1", "c1"]] *= 7
    after = run_panel(changed, config, build_models(config))
    assert len(after) == len(base) == 2 * 4 * 2  # counties x models x feature sets
    np.testing.assert_array_equal(after.predicted_rate.to_numpy(), base.predicted_rate.to_numpy())


def test_media_join_fills_counts_with_zero_and_carries_other_values_forward():
    months = ["2011-01", "2011-02", "2011-04", "2011-05"]  # 2011-03 has no record
    media = pd.DataFrame({"County": "A", "year_month": months, "count": [3.0, 4.0, 0.0, 9.0],
                          "tone": [0.1, 0.2, 0.4, np.nan]})
    spec = MediaSpec(families={"news": FeatureBlock(("count", "tone"), availability_lag=0)}, zero_fill=("count",),
                     log1p=("count",), start="2011-01")
    config = make_config(media=spec, feature_sets=("M",))
    index = pd.period_range("2010-11", "2011-05", freq="M")
    out = media_frame(media, "A", index, config)
    assert out.loc["2010-11":"2010-12"].isna().all().all()  # before coverage: missing
    assert out.at[pd.Period("2011-03", "M"), "count"] == 0.0
    assert out.at[pd.Period("2011-03", "M"), "tone"] == 0.2  # carried from the month before
    assert out.at[pd.Period("2011-05", "M"), "tone"] == 0.4
    assert np.isclose(out.at[pd.Period("2011-05", "M"), "count"], np.log1p(9.0))


def test_panel_from_frame_joins_media_by_county_and_month():
    raw = pd.DataFrame({"County": "A", "Year-Month": [str(m) for m in MONTHS[-24:]], "rate": 1.0, "w1": 2.0})
    spec = MediaSpec(families={"news": FeatureBlock(("count",), availability_lag=0)}, zero_fill=("count",))
    config = make_config(target_col="rate", env_families={"weather": FeatureBlock(("w1",))}, media=spec,
                         feature_sets=("M",), counties=("A",))
    media = pd.DataFrame({"County": "A", "year_month": [str(m) for m in MONTHS[-12:]], "count": 5.0})
    frame = panel_from_frame(raw, config, media)["A"]
    assert frame["count"].iloc[:12].isna().all() and (frame["count"].iloc[12:] == 5.0).all()
    with pytest.raises(ValueError):
        panel_from_frame(raw, config)  # media configured but not given


def test_lstm_inputs_and_importance_groups_follow_the_feature_set():
    config = media_config()
    history = with_media(encoded_panel())["A"].loc[:"2018-06"]
    columns = {fs: set(monthly_inputs(SimpleNamespace(config=config, history=history, feature_set=fs)).columns) - {"month_sin", "month_cos"}
               for fs in ("M", "EM", "RM", "REM")}
    assert columns["M"] == {"m1"} and columns["RM"] == {"rate", "m1"}
    assert "rate" not in columns["EM"] and {"w1", "m1"} <= columns["EM"]
    groups = {fs: {g.name for g in importance_groups(config, fs)} for fs in ("M", "REM", "RE")}
    assert groups["M"] == {"news", "m1"}
    assert {"case_history", "weather", "news", "m1", "w1"} <= groups["REM"]
    assert "news" not in groups["RE"]


def test_media_feature_sets_need_a_media_section():
    with pytest.raises(ValueError):
        make_config(feature_sets=("R", "M"))


def test_random_forest_is_reproducible_and_seed_sensitive():
    config = make_config(models=("random_forest",), model_params={"random_forest": {"params": {"n_estimators": 20}}},
                         eval_start="2019-01", eval_end="2019-03", horizons=(1,))
    panel = random_panel()
    first = run_panel(panel, config, build_models(config))
    pd.testing.assert_frame_equal(first, run_panel(panel, config, build_models(config)))
    other = run_panel(panel, dataclasses.replace(config, seed=7), build_models(config))
    assert not np.allclose(first.predicted_rate, other.predicted_rate)


def test_unified_config_loads_and_plans():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import env_run_all as run_all
    from src.env_forecast.config import load_config_dict

    raw = load_config_dict(ROOT / "configs" / "env_unified.json")
    config = HarnessConfig.from_dict(raw)
    assert config.expanding_window and config.train_start == "2012-01" and config.panel_start == "2011-01"
    assert config.media_columns and set(config.feature_sets) == {"R", "E", "RE", "M", "EM", "RM", "REM"}
    assert all(block.availability_lag == 0 for block in config.media.families.values())
    assert "ag_chemicals" not in config.env_families and "random_forest" in config.models
    runs = run_all.plan(raw, [42, 43, 44], run_all.STAGES, validation=True, caselag_lstm=False)
    variants = [r for r in runs if r.stage == "variants"]
    assert variants and all(r.config.env_families["ag_chemicals"].availability_lag == 0 for r in variants)
    assert all(r.config.name.startswith("env_unified") and r.config.eval_end == "2020-12" for r in runs)
