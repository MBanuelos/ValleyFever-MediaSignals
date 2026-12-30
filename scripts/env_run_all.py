"""
Rerun the whole environmental study from one base config: every harness run, then every analysis.

Stages, in order:
  main      the base config. Seed S0 (the first --seeds value) runs every model; the other seeds run only the
            seed-dependent models (random forest, XGBoost, LSTM) plus seasonal naive.
  caselag   case-data delay of 0 and 3 months. Seed S0 runs every model except the LSTM, the other seeds run
            the random forest, XGBoost and seasonal naive. --caselag-lstm adds the LSTM to both.
  ablation  one run per configs/ablation/*.json (one group or weather subgroup removed), every seed.
  pfi       permutation importance, one run per configs/importance/*.json (files starting with "_" are
            helpers, not runs), every seed.
  variants  one run per configs/variants/*.json (e.g. pesticide at the forecast month), every seed. Not run
            for the frozen study unless asked for with --stages.
  analysis  comparison tables, pooled significance, ablation/importance/case-delay tables and figures, the
            weather split, figures 1-3, and (test period only) the dashboard export.

The stage configs in configs/ablation and configs/importance are written against env_main_tuned. With
another base config, the same overrides are applied to that base, and its runs and analysis outputs get
their own names and folders (scripts/env_study.py). A stage that does not fit the base (for example a weather
subgroup the base does not have) is skipped with a note.

A run whose output folder already exists is skipped: the folder name is a hash of the full config, so an
existing folder is the identical run. --dry-run lists every run and whether it is done.

Test period (2021-2024; CLAUDE.md: scored once, after freezing):
  * --validation-only forecasts targets before test_start only. Use it while the team is still deciding.
  * For env_main_tuned, the existing freeze record results/env/test_freeze.json is checked.
  * For any other base, test-period runs need --test. The first --test run writes a freeze record to
    results/env/studies/<name>/test_freeze.json, and refuses if src/env_forecast, configs or scripts have
    uncommitted changes. Later --test runs refuse if the base config no longer matches the record.

Usage:
  python scripts/env_run_all.py --dry-run                                     # status of the frozen study
  python scripts/env_run_all.py --config configs/<new>.json --validation-only --n-jobs 8
  python scripts/env_run_all.py --config configs/<new>.json --test --n-jobs 8
  python scripts/env_run_all.py --config configs/<new>.json --validation-only --stages analysis
"""
import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_study import FROZEN, run_name, stage_of, study_dir  # noqa: E402
from src.env_forecast.config import HarnessConfig, load_config_dict, merge_config  # noqa: E402
from src.env_forecast.run import run_experiment, validation_only  # noqa: E402

FROZEN_CONFIG = ROOT / "configs" / "env_main_tuned.json"
STAGES = ("main", "caselag", "ablation", "pfi", "variants", "analysis")
SEEDED = ("random_forest", "xgboost", "lstm")
CASE_LAGS = (0, 3)


@dataclasses.dataclass
class Run:
    stage: str
    config: HarnessConfig
    note: str = ""

    @property
    def folder(self) -> Path:
        return ROOT / self.config.output_dir / self.config.experiment_id

    @property
    def done(self) -> bool:
        needed = ["predictions.csv"] + (["importance.csv"] if self.config.importance_draws else [])
        return all((self.folder / f).exists() for f in needed)


def stage_dict(path: Path, base_raw: dict) -> dict:
    """A stage config's settings, with its env_main_tuned ancestor replaced by the chosen base config."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.pop("_comment", None)
    parent = raw.pop("extends", None)
    if parent is None:
        raise ValueError(f"{path} must extend configs/env_main_tuned.json, directly or through a helper.")
    parent_path = (path.parent / parent).resolve()
    parent_raw = base_raw if parent_path == FROZEN_CONFIG.resolve() else stage_dict(parent_path, base_raw)
    return merge_config(parent_raw, raw)


def keep_order(models, wanted) -> tuple:
    return tuple(m for m in models if m in wanted)


def plan(base_raw: dict, seeds: list[int], stages, validation: bool, caselag_lstm: bool) -> list[Run]:
    base = HarnessConfig.from_dict(base_raw)
    s0, others = seeds[0], seeds[1:]
    runs: list[Run] = []

    def add(stage, config, note=""):
        runs.append(Run(stage, validation_only(config) if validation else config, note))

    if "main" in stages:
        add("main", dataclasses.replace(base, seed=s0))
        seeded = keep_order(base.models, ("seasonal_naive", *SEEDED))
        for seed in others:
            add("main", dataclasses.replace(base, models=seeded, seed=seed))

    if "caselag" in stages:
        first = tuple(m for m in base.models if m != "lstm" or caselag_lstm)
        rest = keep_order(base.models, ("seasonal_naive", "random_forest", "xgboost", *(("lstm",) if caselag_lstm else ())))
        for lag in CASE_LAGS:
            lagged = dataclasses.replace(base, name=f"{base.name}_caselag{lag}",
                                         rate=dataclasses.replace(base.rate, availability_lag=lag))
            add("caselag", dataclasses.replace(lagged, models=first, seed=s0))
            for seed in others:
                add("caselag", dataclasses.replace(lagged, models=rest, seed=seed))

    for stage, folder in (("ablation", "ablation"), ("pfi", "importance"), ("variants", "variants")):
        if stage not in stages:
            continue
        for path in sorted((ROOT / "configs" / folder).glob("*.json")):
            if path.name.startswith("_"):
                continue
            raw = stage_dict(path, base_raw)
            raw["name"] = run_name(base.name, stage_of(raw["name"]))
            config = HarnessConfig.from_dict(raw)
            reason = _does_not_fit(stage, config, base)
            if reason:
                print(f"skip {path.relative_to(ROOT)}: {reason}")
                continue
            for seed in seeds:
                add(stage, dataclasses.replace(config, seed=seed), path.relative_to(ROOT).as_posix())
    return runs


def _does_not_fit(stage: str, config: HarnessConfig, base: HarnessConfig) -> str:
    kept, full = set(config.env_columns), set(base.env_columns)
    if stage == "ablation":
        if kept == full:
            return "removes nothing from this base config"
        if not kept < full:
            return f"adds columns the base does not use: {sorted(kept - full)}"
    if stage == "pfi" and kept != full:
        return "its variable groups do not cover exactly the base config's variables"
    return ""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def check_test_freeze(base: HarnessConfig, config_path: Path, seeds, allow_test: bool, dry_run: bool) -> None:
    """Refuse test-period runs that are not covered by a freeze record (see the module docstring)."""
    if base.name == FROZEN:
        record = json.loads((ROOT / "results" / "env" / "test_freeze.json").read_text(encoding="utf-8"))
        current = dataclasses.replace(base, seed=42).config_hash()
        if current != record["config_hash_seed42"]:
            raise SystemExit(f"{FROZEN} no longer matches its freeze record ({current} vs "
                             f"{record['config_hash_seed42']}). Do not change the frozen config.")
        return
    record_path = study_dir(ROOT, base.name) / "test_freeze.json"
    if not allow_test and not dry_run:
        raise SystemExit("This would score the test period (2021-2024). Use --validation-only, or --test once the "
                         "configuration is final; --test writes a freeze record first.")
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["config_hash"] != base.config_hash():
            raise SystemExit(f"{config_path} changed after it was frozen ({record_path}). The test period is "
                             "scored once; start a new study name instead of editing a frozen one.")
        return
    if dry_run:
        print(f"(dry run) a --test run would first write the freeze record {record_path.relative_to(ROOT)}")
        return
    dirty = _git("status", "--porcelain", "--", "src/env_forecast", "configs", "scripts")
    if dirty:
        raise SystemExit(f"Commit these changes before freezing:\n{dirty}")
    files = sorted({*(ROOT / "configs").rglob("*.json"), *(ROOT / "src" / "env_forecast").glob("*.py")})
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps({
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "note": "Frozen before the test-period run. Do not change these files or re-tune after seeing test results.",
        "git_head": _git("rev-parse", "HEAD"),
        "config_path": config_path.relative_to(ROOT).as_posix(),
        "config_hash": base.config_hash(),
        "seeds": list(seeds),
        "file_sha256": {p.relative_to(ROOT).as_posix(): _sha256(p) for p in files},
        "resolved_config": json.loads(json.dumps(base.to_dict(), default=str)),
    }, indent=2), encoding="utf-8")
    print(f"wrote freeze record {record_path.relative_to(ROOT)}")


def analyses(base: str, validation: bool) -> list[list[str]]:
    """Analysis commands for a study, from saved runs only."""
    main, py = run_name(base, "", validation), sys.executable
    out = study_dir(ROOT, base, validation).relative_to(ROOT)
    flags = ["--name", base] + (["--validation-only"] if validation else [])
    periods = ["validation"] + ([] if validation else ["test"])
    commands = [[py, "scripts/env_model_comparison.py", ".", main, "--period", p,
                 "--out", str(out / f"main_comparison_{main}_{p}")] for p in periods]
    commands += [
        [py, "scripts/env_pooled_significance.py", ".", "--name", main, "--out", str(out / "pooled_significance")],
        [py, "scripts/env_importance_analysis.py", ".", *flags],
        [py, "scripts/env_weather_split_analysis.py", ".", *flags],
        [py, "scripts/env_plots.py", ".", "--name", main, "--out", str(out / "figures")],
    ]
    if not validation:
        commands.append([py, "scripts/env_export_dashboard.py", ".", "--name", base, "--out", str(out / "dashboard_export")])
    return commands


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=FROZEN_CONFIG, help="base config (default: the frozen study)")
    ap.add_argument("--stages", nargs="+", choices=STAGES, help="default: all (the frozen study: all but variants)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--n-jobs", type=int, default=8, help="counties run in parallel within each run")
    ap.add_argument("--validation-only", action="store_true", help="forecast only targets before test_start")
    ap.add_argument("--test", action="store_true", help="allow scoring the test period for a non-frozen base config")
    ap.add_argument("--caselag-lstm", action="store_true", help="include the LSTM in the case-delay runs")
    ap.add_argument("--dry-run", action="store_true", help="list the runs and their status; run nothing")
    args = ap.parse_args()

    config_path = args.config.resolve()
    base_raw = load_config_dict(config_path)
    base = HarnessConfig.from_dict(base_raw)
    if args.stages is None:
        args.stages = [s for s in STAGES if not (base.name == FROZEN and s == "variants")]
    if not args.validation_only:
        check_test_freeze(base, config_path, args.seeds, args.test, args.dry_run)

    runs = plan(base_raw, args.seeds, args.stages, args.validation_only, args.caselag_lstm)
    todo = [r for r in runs if not r.done]
    print(f"\nStudy {base.name} ({'validation only' if args.validation_only else 'validation + test'}), "
          f"{len(runs)} runs, {len(todo)} to do:")
    for r in runs:
        status = "done" if r.done else "TO DO"
        print(f"  {status:5s}  {r.stage:8s} {r.config.experiment_id:42s} seed={r.config.seed} "
              f"models={','.join(r.config.models)}")
    if args.dry_run:
        if "analysis" in args.stages:
            print("\nthen the analyses:")
            for command in analyses(base.name, args.validation_only):
                print("  " + " ".join(command[1:]))
        return

    for i, r in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {r.stage}: {r.config.experiment_id} (seed {r.config.seed})", flush=True)
        run_experiment(r.config, n_jobs=args.n_jobs)
    if "analysis" in args.stages:
        for command in analyses(base.name, args.validation_only):
            print("\n$ " + " ".join(command[1:]), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
