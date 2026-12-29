"""Output contract for a run: where configs/checkpoints/logs/eval results go.

A single self-contained run directory is the source of truth (wandb optional):

    results/<run_id>/
        config.yaml                         # merged config snapshot
        checkpoints/epoch<N>.pth
        train.log / eval.log                # loguru file sinks
        eval/
            retrieval.csv  zero_shot.csv  segmentation.csv  grounding.csv
            confusion/<dataset>.csv         # raw confusion matrix (zs + seg)

``run_id`` is derived from the config path + seed, e.g.
``configs/pal/vitl_roberta/token_k512.yaml`` + seed 44 -> ``pal-vitl_roberta-token_k512_seed44``.

Eval CSVs are tidy-long: one row per scalar measurement, with descriptor columns
and a single ``value``. Non-scalar outputs (confusion matrices) are written
separately under ``eval/confusion/``; per-class metrics are recoverable from there.
"""
import csv
from pathlib import Path

import yaml
from loguru import logger

EVAL_CSV_COLUMNS = ["run_id", "method", "seed", "task", "dataset", "direction", "metric", "value"]


def derive_run_id(config_path, seed) -> str:
    """``configs/pal/vitl_roberta/token_k512.yaml`` + 44 -> ``pal-vitl_roberta-token_k512_seed44``.

    Directory components under a ``configs`` anchor (if present) are joined with
    ``-`` and the file stem appended; otherwise just the file stem is used. The
    result is shell-safe (no spaces/parens) and maps 1:1 to the configs tree.
    """
    p = Path(config_path)
    parts = list(p.with_suffix("").parts)
    if "configs" in parts:
        # components under the configs/ anchor, joined -> pal-vitl_roberta-token_k512
        stem = "-".join(parts[parts.index("configs") + 1:])
    else:
        # path outside configs/ (edge case): just the file stem
        stem = p.stem
    return f"{stem}_seed{seed}"


def run_dir(save_path, run_id) -> Path:
    return Path(save_path) / run_id


def eval_dir(save_path, run_id) -> Path:
    return run_dir(save_path, run_id) / "eval"


def checkpoints_dir(save_path, run_id) -> Path:
    return run_dir(save_path, run_id) / "checkpoints"


def snapshot_config(save_path, run_id, merged_config) -> Path:
    """Dump the resolved (merged) config into the run dir so the run is self-describing."""
    d = run_dir(save_path, run_id)
    d.mkdir(parents=True, exist_ok=True)
    out = d / "config.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(merged_config, f, sort_keys=False, default_flow_style=False)
    return out


def add_file_logger(save_path, run_id, name: str, level: str = "INFO"):
    """Add a loguru file sink at ``results/<run_id>/<name>.log`` (keeps the console sink too).

    Returns the loguru handler id so the caller can ``logger.remove(id)`` if desired.
    """
    d = run_dir(save_path, run_id)
    d.mkdir(parents=True, exist_ok=True)
    return logger.add(d / f"{name}.log", level=level, enqueue=True,
                      backtrace=False, diagnose=False)


# --------------------------------------------------------------------------- #
# tidy-long eval CSV
# --------------------------------------------------------------------------- #
def _is_scalar(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def rows_from_scores(run_id, seed, task, score_dict, *, method="", direction="",
                     dataset=None):
    """Flatten a ``{"<dataset>/<metric>": value}`` (or ``{"<metric>": value}``) score
    dict into tidy-long rows, keeping only scalar values.

    - ``"stl10/top1_acc_micro": 0.94`` -> dataset=stl10, metric=top1_acc_micro
    - with ``dataset=`` given, keys are treated as bare metric names.
    ``method`` identifies the alignment/decode method (e.g. PALAlignmentLayer,
    anchor_codebook); it is the run's single method for retrieval/zero-shot and the
    per-method value for segmentation. Non-scalar entries (confusion matrices,
    per-class lists, wandb Images) are skipped.
    """
    rows = []
    for key, value in score_dict.items():
        if not _is_scalar(value):
            continue
        if dataset is None and "/" in key:
            ds, metric = key.split("/", 1)
        else:
            ds, metric = (dataset if dataset is not None else ""), key
        rows.append({
            "run_id": run_id, "method": method, "seed": seed, "task": task,
            "dataset": ds, "direction": direction,
            "metric": metric, "value": float(value),
        })
    return rows


def write_eval_csv(path, rows, append=False):
    """Write tidy-long rows to ``path`` (creates parent dirs).

    ``append=False`` (default) overwrites — the right mode when one invocation
    produces all rows (retrieval / zero-shot / grounding). ``append=True`` appends
    and writes the header only for a new file — used by the segmentation CLI, which
    is invoked once per dataset and accumulates them into one segmentation.csv.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    write_header = not (append and path.exists())
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=EVAL_CSV_COLUMNS)
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in EVAL_CSV_COLUMNS})
    return path


def write_confusion(path, matrix, class_names=None):
    """Write a raw confusion matrix (numbers) as CSV: header = class names, each row
    prefixed with the true-class label. per-class IoU/acc/F1/balanced-acc are all
    recoverable from this. ``matrix`` is a 2-D list / numpy array / tensor.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mat = matrix.tolist() if hasattr(matrix, "tolist") else [list(r) for r in matrix]
    n = len(mat)
    names = list(class_names) if class_names is not None else [str(i) for i in range(n)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + names)
        for i, row in enumerate(mat):
            label = names[i] if i < len(names) else str(i)
            w.writerow([label] + list(row))
    return path
