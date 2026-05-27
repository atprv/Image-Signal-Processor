"""
Post-hoc guarded selection of the best Optuna trial.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


TRIAL_STATE_COMPLETE_VALUES: tuple[Any, ...] = (1, "COMPLETE")


@dataclass
class TrialRecord:
    trial_id: int
    number: int
    objective: float
    user_attrs: dict[str, Any]
    params: dict[str, Any]

    def per_scene(self) -> dict[str, dict[str, float]]:
        per = self.user_attrs.get("per_scene", {})
        if isinstance(per, dict):
            return per
        return {}

    def scene_vif(self, scene: str) -> float | None:
        per = self.per_scene().get(scene)
        if not isinstance(per, dict):
            return None
        try:
            return float(per["vif"])
        except (KeyError, TypeError, ValueError):
            return None

    def scene_unique(self, scene: str) -> float | None:
        per = self.per_scene().get(scene)
        if not isinstance(per, dict):
            return None
        try:
            return float(per["unique"])
        except (KeyError, TypeError, ValueError):
            return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Optuna output directory containing optuna_isp_knobs.db and optuna_best_params.json.",
    )
    p.add_argument(
        "--absolute-min",
        type=float,
        default=0.6,
        help="Per-scene VIF lower bound (default 0.6).",
    )
    p.add_argument(
        "--scenes",
        nargs="+",
        default=("day", "night"),
        help="Scenes that must satisfy the VIF lower bound. Default: day night (mini-val scenes).",
    )
    p.add_argument(
        "--unique-min",
        type=float,
        default=0.0,
        help="Per-scene UNIQUE lower bound (default 0.0, i.e. UNIQUE > 0).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path. Default: <input-dir>/optuna_best_params_guarded.json.",
    )
    return p.parse_args()


def load_completed_trials(db_path: Path) -> list[TrialRecord]:
    if not db_path.is_file():
        raise FileNotFoundError(db_path)

    with sqlite3.connect(db_path) as con:
        placeholders = ",".join("?" * len(TRIAL_STATE_COMPLETE_VALUES))
        trial_rows = con.execute(
            f"select trial_id, number from trials where state in ({placeholders})",
            TRIAL_STATE_COMPLETE_VALUES,
        ).fetchall()

        attrs_rows = con.execute(
            "select trial_id, key, value_json from trial_user_attributes"
        ).fetchall()
        param_rows = con.execute(
            "select trial_id, param_name, param_value, distribution_json from trial_params"
        ).fetchall()
        value_rows = con.execute("select trial_id, value from trial_values").fetchall()

    attrs_by_trial: dict[int, dict[str, Any]] = {}
    for trial_id, key, value_json in attrs_rows:
        try:
            attrs_by_trial.setdefault(trial_id, {})[key] = json.loads(value_json)
        except (TypeError, json.JSONDecodeError):
            attrs_by_trial.setdefault(trial_id, {})[key] = value_json

    params_by_trial: dict[int, dict[str, Any]] = {}
    for trial_id, name, value, distribution_json in param_rows:
        actual: Any = value
        try:
            dist = json.loads(distribution_json) if distribution_json else {}
        except (TypeError, json.JSONDecodeError):
            dist = {}
        attrs = dist.get("attributes", {}) if isinstance(dist, dict) else {}
        choices = attrs.get("choices") if isinstance(attrs, dict) else None
        if isinstance(choices, list) and isinstance(value, (int, float)):
            idx = int(value)
            if 0 <= idx < len(choices):
                actual = choices[idx]
        elif dist.get("name") == "IntDistribution":
            actual = int(value)
        params_by_trial.setdefault(trial_id, {})[name] = actual

    objective_by_trial: dict[int, float] = {}
    for trial_id, value in value_rows:
        if value is not None:
            objective_by_trial[trial_id] = float(value)

    out: list[TrialRecord] = []
    for trial_id, number in trial_rows:
        objective = objective_by_trial.get(trial_id)
        if objective is None:
            continue
        out.append(
            TrialRecord(
                trial_id=int(trial_id),
                number=int(number),
                objective=float(objective),
                user_attrs=attrs_by_trial.get(trial_id, {}),
                params=params_by_trial.get(trial_id, {}),
            )
        )
    return out


def find_unconstrained_winner(trials: list[TrialRecord]) -> TrialRecord:
    return max(trials, key=lambda r: r.objective)


def find_guarded_winner(
    trials: list[TrialRecord],
    threshold: float,
    scenes: tuple[str, ...],
    unique_min: float = 0.0,
) -> TrialRecord:
    feasible: list[TrialRecord] = []
    for r in trials:
        ok = True
        for scene in scenes:
            v = r.scene_vif(scene)
            if v is None or v < threshold:
                ok = False
                break
            u = r.scene_unique(scene)
            if u is None or u <= unique_min:
                ok = False
                break
        if ok:
            feasible.append(r)
    if not feasible:
        raise RuntimeError(
            f"No feasible trial: no completed trial has VIF >= {threshold} "
            f"and UNIQUE > {unique_min} on every scene in {list(scenes)}."
        )
    return max(feasible, key=lambda r: r.objective), feasible


def build_payload(
    winner: TrialRecord,
    unconstrained: TrialRecord,
    threshold: float,
    scenes: tuple[str, ...],
    reference_payload: dict[str, Any],
    feasible_count: int,
    total_completed: int,
) -> dict[str, Any]:
    knobs = winner.user_attrs.get("knobs") or winner.params
    payload: dict[str, Any] = {
        "study_name": reference_payload.get("study_name", "isp_knobs_discrete_v2"),
        "selection_rule": (
            f"best objective among completed trials with per-scene "
            f"VIF >= {threshold} on scenes={list(scenes)}."
        ),
        "best_trial": winner.number,
        "best_value": winner.objective,
        "best_params": dict(knobs),
        "best_user_attrs": dict(winner.user_attrs),
        "guard": {
            "absolute_min": threshold,
            "guarded_scenes": list(scenes),
            "feasible_trials": feasible_count,
            "total_completed_trials": total_completed,
        },
        "unconstrained_winner": {
            "trial": unconstrained.number,
            "objective": unconstrained.objective,
            "per_scene_vif": {scene: unconstrained.scene_vif(scene) for scene in scenes},
        },
        "search_ranges": reference_payload.get("search_ranges", {}),
        "objective": reference_payload.get(
            "objective",
            "mean_over_scenes(VIF_norm + a*NRQM_norm + b*UNIQUE_norm)",
        ),
        "ckpt": reference_payload.get("ckpt", ""),
        "construction_kwargs": dict(knobs),
        "diff_trained_state_keys": reference_payload.get("diff_trained_state_keys", []),
    }
    return payload


def print_summary(
    winner: TrialRecord,
    unconstrained: TrialRecord,
    threshold: float,
    scenes: tuple[str, ...],
    feasible_count: int,
    total_completed: int,
    unique_min: float = 0.0,
) -> None:
    print("=" * 72)
    print("Guarded Optuna selection")
    print("=" * 72)
    print(
        f"Threshold:           VIF_s >= {threshold} AND UNIQUE_s > {unique_min} "
        f"for s in {list(scenes)}"
    )
    print(f"Completed trials:    {total_completed}")
    print(f"Feasible trials:     {feasible_count}/{total_completed}")
    print()

    if winner.number == unconstrained.number:
        print("The unconstrained winner already satisfies the guard; no")
        print("compromise needed.")
        print()

    print(f"Guarded winner:      trial {winner.number}")
    print(f"  objective          = {winner.objective:.6f}")
    print(f"  avg_vif            = {winner.user_attrs.get('avg_vif', 'NA')}")
    print(f"  avg_nrqm           = {winner.user_attrs.get('avg_nrqm', 'NA')}")
    print(f"  avg_unique         = {winner.user_attrs.get('avg_unique', 'NA')}")
    for scene in scenes:
        v = winner.scene_vif(scene)
        marker = "  " if v is None or v >= threshold else "  !"
        print(
            f"  {scene:<6s} VIF       ={marker}{v:.4f}"
            if v is not None
            else f"  {scene:<6s} VIF       =   <missing>"
        )
    print(f"  knobs              = {winner.user_attrs.get('knobs', winner.params)}")
    print()

    if winner.number != unconstrained.number:
        print(f"Unconstrained winner: trial {unconstrained.number}")
        print(f"  objective          = {unconstrained.objective:.6f}")
        for scene in scenes:
            v = unconstrained.scene_vif(scene)
            marker = "  " if v is None or v >= threshold else "  !"
            print(
                f"  {scene:<6s} VIF       ={marker}{v:.4f}"
                if v is not None
                else f"  {scene:<6s} VIF       =   <missing>"
            )
        delta = unconstrained.objective - winner.objective
        rel = 100.0 * delta / unconstrained.objective if unconstrained.objective else 0.0
        print()
        print(f"Guard cost: delta Q = {delta:.6f}  ({rel:.2f}% relative to unconstrained)")


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir
    if not input_dir.is_absolute():
        input_dir = (ROOT / input_dir).resolve()

    db_path = input_dir / "optuna_isp_knobs.db"
    reference_path = input_dir / "optuna_best_params.json"

    trials = load_completed_trials(db_path)
    if not trials:
        raise RuntimeError(f"No completed trials in {db_path}")

    unconstrained = find_unconstrained_winner(trials)
    scenes = tuple(args.scenes)
    winner, feasible = find_guarded_winner(
        trials, args.absolute_min, scenes, unique_min=args.unique_min
    )

    reference_payload: dict[str, Any] = {}
    if reference_path.is_file():
        with open(reference_path, encoding="utf-8") as f:
            reference_payload = json.load(f)

    payload = build_payload(
        winner=winner,
        unconstrained=unconstrained,
        threshold=args.absolute_min,
        scenes=scenes,
        reference_payload=reference_payload,
        feasible_count=len(feasible),
        total_completed=len(trials),
    )

    out_path = args.out or input_dir / "optuna_best_params_guarded.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print_summary(
        winner=winner,
        unconstrained=unconstrained,
        threshold=args.absolute_min,
        scenes=scenes,
        feasible_count=len(feasible),
        total_completed=len(trials),
        unique_min=args.unique_min,
    )
    print()
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
