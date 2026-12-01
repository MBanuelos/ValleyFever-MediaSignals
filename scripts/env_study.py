"""
Run names and output folders for one environmental study, shared by env_run_all.py and the analysis scripts.

A study is a base config plus its derived runs (case delay, ablations, permutation importance). The frozen
study `env_main_tuned` keeps its historical run names and output folders, so its experiment ids and files
are unchanged. Any other base config gets its own prefixed run names and an output folder under
results/env/studies/, so two studies never mix.

Stages are named without the base: "" (the base run itself), "caselag0", "pfi", "ablate_no_<group>",
"pfi_weather_split".
"""
from pathlib import Path

FROZEN = "env_main_tuned"
# stages whose runs were named without the base prefix in the frozen study
_UNPREFIXED_IN_FROZEN = ("ablate_", "pfi_weather_split")


def run_name(base: str, stage: str = "", validation_only: bool = False) -> str:
    """Config name of a stage's runs (the experiment id adds the config hash)."""
    if not stage:
        name = base
    elif base == FROZEN and stage.startswith(_UNPREFIXED_IN_FROZEN):
        name = stage
    else:
        name = f"{base}_{stage}"
    return f"{name}_val" if validation_only else name


def stage_of(config_name: str) -> str:
    """Stage token of a stage config written against the frozen study (e.g. env_main_tuned_pfi -> pfi)."""
    return config_name[len(FROZEN) + 1:] if config_name.startswith(FROZEN + "_") else config_name


def study_dir(root, base: str, validation_only: bool = False) -> Path:
    """Folder for a study's analysis outputs: results/env for the frozen study, else results/env/studies/<name>."""
    env = Path(root) / "results" / "env"
    if base == FROZEN and not validation_only:
        return env
    return env / "studies" / run_name(base, "", validation_only)
