"""The one-command rerun script reproduces the frozen study's runs and keeps other studies separate."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import env_run_all as run_all  # noqa: E402
from env_study import FROZEN, run_name, stage_of, study_dir  # noqa: E402
from src.env_forecast.config import HarnessConfig, load_config_dict  # noqa: E402

STAGE_FILES = sorted(p for folder in ("ablation", "importance") for p in (ROOT / "configs" / folder).glob("*.json")
                     if not p.name.startswith("_"))
SEEDS = [42, 43, 44]


def frozen_raw():
    return load_config_dict(run_all.FROZEN_CONFIG)


@pytest.mark.parametrize("path", STAGE_FILES, ids=lambda p: p.stem)
def test_stage_config_on_frozen_base_equals_the_config_file(path):
    raw = run_all.stage_dict(path, frozen_raw())
    raw["name"] = run_name(FROZEN, stage_of(raw["name"]))
    assert HarnessConfig.from_dict(raw) == HarnessConfig.from_json(path)


def test_run_names_keep_the_frozen_study_unchanged():
    assert run_name(FROZEN) == "env_main_tuned"
    assert run_name(FROZEN, "caselag0") == "env_main_tuned_caselag0"
    assert run_name(FROZEN, "pfi") == "env_main_tuned_pfi"
    assert run_name(FROZEN, "ablate_no_weather") == "ablate_no_weather"
    assert run_name(FROZEN, "pfi_weather_split") == "pfi_weather_split"
    assert run_name(FROZEN, "ablate_no_weather", validation_only=True) == "ablate_no_weather_val"
    assert run_name("unified", "ablate_no_weather") == "unified_ablate_no_weather"
    assert run_name("unified", "pfi", validation_only=True) == "unified_pfi_val"
    assert stage_of("env_main_tuned_pfi") == "pfi" and stage_of("ablate_no_wind") == "ablate_no_wind"
    assert study_dir(ROOT, FROZEN) == ROOT / "results" / "env"
    assert study_dir(ROOT, "unified", True) == ROOT / "results" / "env" / "studies" / "unified_val"


def test_frozen_plan_reproduces_the_frozen_experiment():
    runs = run_all.plan(frozen_raw(), SEEDS, run_all.STAGES, validation=False, caselag_lstm=False)
    by_stage = {stage: [r for r in runs if r.stage == stage] for stage in run_all.STAGES}
    assert [len(by_stage[s]) for s in ("main", "caselag", "ablation", "pfi")] == [3, 6, 24, 6]
    assert by_stage["main"][0].config.experiment_id == "env_main_tuned_753eb46c"  # results/env/test_freeze.json
    assert by_stage["main"][1].config.models == ("seasonal_naive", "xgboost", "lstm")
    assert all("lstm" not in r.config.models for r in by_stage["caselag"])
    assert len({r.config.experiment_id for r in runs}) == len(runs)


def test_new_study_gets_its_own_names_and_validation_cutoff():
    raw = dict(frozen_raw(), name="unified")
    frozen_ids = {r.config.experiment_id for r in run_all.plan(frozen_raw(), SEEDS, run_all.STAGES, False, False)}
    runs = run_all.plan(raw, SEEDS, run_all.STAGES, validation=True, caselag_lstm=True)
    assert all(r.config.name.startswith("unified") and r.config.name.endswith("_val") for r in runs)
    assert all(r.config.eval_end == "2020-12" for r in runs)
    assert not frozen_ids & {r.config.experiment_id for r in runs}
    assert all("lstm" in r.config.models for r in runs if r.stage == "caselag")


def test_ablations_that_do_not_fit_the_base_are_skipped():
    raw = frozen_raw()
    raw["env_families"] = {k: v for k, v in raw["env_families"].items() if k != "weather"}
    runs = run_all.plan(dict(raw, name="no_weather_study"), [42], ("ablation", "pfi"), False, False)
    names = {r.config.name for r in runs}
    assert "no_weather_study_ablate_no_precipitation" in names
    assert not any("wind" in n or "humidity" in n or "soil" in n or n.endswith("no_weather") for n in names)
    assert "no_weather_study_pfi_weather_split" not in names and "no_weather_study_pfi" in names
