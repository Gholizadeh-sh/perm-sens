"""Build publication-ready tables and figures from completed experiment outputs."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MethodSpec:
    difference_set: str
    method: str
    experiment_name: str
    display_name: str
    order: int


DEFAULT_METHOD_SPECS: tuple[MethodSpec, ...] = (
    MethodSpec("DA", "baseline", "present_r5_da_k4_pilot", "Canonical MLP", 0),
    MethodSpec("DA", "context", "present_r5_da_k4_context", "Context-only MLP", 1),
    MethodSpec("DA", "augmented", "present_r5_da_k4_augmented60", "Permutation-augmented MLP", 2),
    MethodSpec("DA", "invariant", "present_r5_da_k4_invariant", "Invariant MLP", 3),
    MethodSpec("DB", "baseline", "present_r5_db_k4_pilot", "Canonical MLP", 0),
    MethodSpec("DB", "augmented", "present_r5_db_k4_augmented", "Permutation-augmented MLP", 1),
    MethodSpec("DB", "invariant", "present_r5_db_k4_invariant", "Invariant MLP", 2),
)

FIXED_ORDER_EXPERIMENT = "present_r5_da_k4_fixed_2301"


MAIN_METRICS: tuple[str, ...] = (
    "trainable_parameters",
    "canonical_accuracy",
    "canonical_auc",
    "mean_auc",
    "worst_auc",
    "auc_range",
    "mean_flip_rate_vs_reference",
    "max_flip_rate_vs_reference",
    "mean_per_sample_probability_range",
    "p95_per_sample_probability_range",
    "max_per_sample_probability_range",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_aggregate_rows(aggregate_dir: str | Path) -> list[dict[str, Any]]:
    aggregate_dir = Path(aggregate_dir).resolve()
    json_path = aggregate_dir / "aggregate.json"
    csv_path = aggregate_dir / "aggregate.csv"
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rows = payload.get("aggregate", [])
        if rows:
            return rows
    if csv_path.exists():
        return _read_csv(csv_path)
    raise FileNotFoundError(
        f"aggregate.json or aggregate.csv not found under {aggregate_dir}"
    )


def _to_float(value: Any, *, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _format_mean_std(mean: Any, std: Any, *, digits: int = 4) -> str:
    mean_value = _to_float(mean)
    std_value = _to_float(std, default=0.0)
    if not np.isfinite(mean_value):
        return "--"
    return f"{mean_value:.{digits}f} ± {std_value:.{digits}f}"


def _lookup_rows(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["experiment_name"]): row for row in rows}


def build_main_result_rows(
    aggregate_rows: list[dict[str, Any]],
    *,
    specs: Iterable[MethodSpec] = DEFAULT_METHOD_SPECS,
) -> list[dict[str, Any]]:
    by_experiment = _lookup_rows(aggregate_rows)
    result: list[dict[str, Any]] = []
    for spec in specs:
        if spec.experiment_name not in by_experiment:
            continue
        source = by_experiment[spec.experiment_name]
        row: dict[str, Any] = {
            "difference_set": spec.difference_set,
            "method": spec.method,
            "display_name": spec.display_name,
            "experiment_name": spec.experiment_name,
            "n_seeds": int(float(source.get("n_seeds", 0))),
            "order": spec.order,
        }
        for metric in MAIN_METRICS:
            row[f"{metric}_mean"] = _to_float(source.get(f"{metric}_mean"))
            row[f"{metric}_std"] = _to_float(
                source.get(f"{metric}_std"), default=0.0
            )
        result.append(row)
    return sorted(result, key=lambda row: (row["difference_set"], row["order"]))


def build_fixed_order_control_row(
    aggregate_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    source = _lookup_rows(aggregate_rows).get(FIXED_ORDER_EXPERIMENT)
    if source is None:
        return None
    return {
        "experiment_name": FIXED_ORDER_EXPERIMENT,
        "training_order": "2-3-0-1",
        "canonical_auc_mean": _to_float(source.get("canonical_auc_mean")),
        "canonical_auc_std": _to_float(source.get("canonical_auc_std"), default=0.0),
        "reference_auc_mean": _to_float(source.get("reference_auc_mean")),
        "reference_auc_std": _to_float(source.get("reference_auc_std"), default=0.0),
        "mean_auc_mean": _to_float(source.get("mean_auc_mean")),
        "mean_auc_std": _to_float(source.get("mean_auc_std"), default=0.0),
        "auc_range_mean": _to_float(source.get("auc_range_mean")),
        "auc_range_std": _to_float(source.get("auc_range_std"), default=0.0),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty table")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _latex_escape(value: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    return value


def write_main_latex_table(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Permutation sensitivity and mitigation results on PRESENT-64/80 at five rounds. Values are mean $\pm$ standard deviation over three seeds.}",
        r"\label{tab:present-permutation-main}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Set & Method & Parameters & Canonical AUC & Mean AUC & Worst AUC & AUC range & Mean prob. range \\",
        r"\midrule",
    ]
    previous_set: str | None = None
    for row in rows:
        difference_set = str(row["difference_set"])
        if previous_set is not None and difference_set != previous_set:
            lines.append(r"\midrule")
        previous_set = difference_set
        params = int(round(row["trainable_parameters_mean"]))
        lines.append(
            "{} & {} & {:,} & {} & {} & {} & {} & {} \\\\".format(
                _latex_escape(difference_set),
                _latex_escape(str(row["display_name"])),
                params,
                _format_mean_std(
                    row["canonical_auc_mean"], row["canonical_auc_std"]
                ),
                _format_mean_std(row["mean_auc_mean"], row["mean_auc_std"]),
                _format_mean_std(row["worst_auc_mean"], row["worst_auc_std"]),
                _format_mean_std(row["auc_range_mean"], row["auc_range_std"]),
                _format_mean_std(
                    row["mean_per_sample_probability_range_mean"],
                    row["mean_per_sample_probability_range_std"],
                ),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_fixed_order_latex_table(path: Path, row: dict[str, Any]) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Fixed-order control on the DA difference set. The same flattened MLP is trained using order $(2,3,0,1)$.}",
        r"\label{tab:fixed-order-control}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Training order & AUC on $(0,1,2,3)$ & AUC on training order \\",
        r"\midrule",
        "{} & {} & {} \\\\".format(
            _latex_escape(str(row["training_order"])),
            _format_mean_std(row["canonical_auc_mean"], row["canonical_auc_std"]),
            _format_mean_std(row["reference_auc_mean"], row["reference_auc_std"]),
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_permutation_curves(
    *,
    run_root: str | Path,
    experiment_name: str,
) -> pd.DataFrame:
    run_root = Path(run_root).resolve()
    frames: list[pd.DataFrame] = []
    for path in sorted(
        (run_root / experiment_name).glob("*/permutation_evaluation/permutation_metrics.csv")
    ):
        frame = pd.read_csv(path)
        summary_path = path.parent / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            frame["seed"] = int(summary["seed"])
        else:
            frame["seed"] = path.parents[1].name
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(
            f"no permutation metrics found for experiment {experiment_name}"
        )
    combined = pd.concat(frames, ignore_index=True)
    grouped = (
        combined.groupby(["permutation_index", "order"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            accuracy_mean=("accuracy", "mean"),
            flip_mean=("prediction_flip_rate_vs_reference", "mean"),
        )
        .sort_values("permutation_index")
    )
    grouped["auc_std"] = grouped["auc_std"].fillna(0.0)
    return grouped


def plot_permutation_auc(
    *,
    output_path: Path,
    run_root: str | Path,
    specs: Iterable[MethodSpec],
    difference_set: str,
) -> None:
    selected = [spec for spec in specs if spec.difference_set == difference_set]
    if not selected:
        raise ValueError(f"no methods configured for difference set {difference_set}")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    labels: list[str] | None = None
    x: np.ndarray | None = None
    for spec in selected:
        curve = collect_permutation_curves(
            run_root=run_root, experiment_name=spec.experiment_name
        )
        current_x = curve["permutation_index"].to_numpy(dtype=float)
        mean = curve["auc_mean"].to_numpy(dtype=float)
        std = curve["auc_std"].to_numpy(dtype=float)
        ax.plot(current_x, mean, marker="o", markersize=3, linewidth=1.5, label=spec.display_name)
        ax.fill_between(current_x, mean - std, mean + std, alpha=0.12)
        labels = curve["order"].astype(str).tolist()
        x = current_x
    assert labels is not None and x is not None
    ax.set_title(f"PRESENT-64/80: AUC across all row permutations ({difference_set})")
    ax.set_xlabel("Global row permutation")
    ax.set_ylabel("ROC-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_method_summary(output_path: Path, rows: list[dict[str, Any]]) -> None:
    frames = []
    for row in rows:
        for metric_name, label in (
            ("canonical_auc_mean", "Canonical"),
            ("mean_auc_mean", "Mean permutation"),
            ("worst_auc_mean", "Worst permutation"),
        ):
            frames.append(
                {
                    "difference_set": row["difference_set"],
                    "method": row["display_name"],
                    "metric": label,
                    "value": row[metric_name],
                }
            )
    frame = pd.DataFrame(frames)
    sets = list(dict.fromkeys(frame["difference_set"].tolist()))
    fig, axes = plt.subplots(1, len(sets), figsize=(13, 5), sharey=True)
    if len(sets) == 1:
        axes = [axes]
    for ax, difference_set in zip(axes, sets, strict=True):
        subset = frame[frame["difference_set"] == difference_set]
        methods = list(dict.fromkeys(subset["method"].tolist()))
        metrics = ["Canonical", "Mean permutation", "Worst permutation"]
        x = np.arange(len(methods), dtype=float)
        width = 0.24
        for index, metric in enumerate(metrics):
            values = [
                float(
                    subset[(subset["method"] == method) & (subset["metric"] == metric)][
                        "value"
                    ].iloc[0]
                )
                for method in methods
            ]
            ax.bar(x + (index - 1) * width, values, width=width, label=metric)
        ax.set_title(f"Difference set {difference_set}")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=25, ha="right")
        ax.set_ylim(0.70, 0.97)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("ROC-AUC")
    axes[-1].legend(loc="lower right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_paper_artifacts(
    *,
    aggregate_dir: str | Path,
    run_root: str | Path,
    output_dir: str | Path,
    specs: Iterable[MethodSpec] = DEFAULT_METHOD_SPECS,
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_rows = load_aggregate_rows(aggregate_dir)
    main_rows = build_main_result_rows(aggregate_rows, specs=specs)
    if not main_rows:
        raise ValueError("none of the configured experiments were found")

    _write_csv(output_dir / "main_results.csv", main_rows)
    write_main_latex_table(output_dir / "main_results.tex", main_rows)

    fixed_row = build_fixed_order_control_row(aggregate_rows)
    if fixed_row is not None:
        _write_csv(output_dir / "fixed_order_control.csv", [fixed_row])
        write_fixed_order_latex_table(output_dir / "fixed_order_control.tex", fixed_row)

    specs_tuple = tuple(specs)
    for difference_set in sorted({spec.difference_set for spec in specs_tuple}):
        plot_permutation_auc(
            output_path=output_dir / f"permutation_auc_{difference_set.lower()}.png",
            run_root=run_root,
            specs=specs_tuple,
            difference_set=difference_set,
        )
    plot_method_summary(output_dir / "auc_summary.png", main_rows)

    generated_files = sorted(path.name for path in output_dir.iterdir())
    if "paper_summary.json" not in generated_files:
        generated_files.append("paper_summary.json")
        generated_files.sort()
    summary = {
        "aggregate_dir": str(Path(aggregate_dir).resolve()),
        "run_root": str(Path(run_root).resolve()),
        "main_results": main_rows,
        "fixed_order_control": fixed_row,
        "generated_files": generated_files,
    }
    (output_dir / "paper_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
