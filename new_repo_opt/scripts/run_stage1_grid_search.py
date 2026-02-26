#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
MAIN_PY = ROOT / "new_repo_opt" / "main.py"


@dataclass(frozen=True)
class GridTask:
    task_id: int
    beta: float
    score_mode: str
    run_dir: Path
    run_name: str


def parse_csv_floats(text: str) -> list[float]:
    vals: list[float] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        vals.append(float(p))
    if not vals:
        raise ValueError(f"Empty float list: {text!r}")
    return vals


def parse_csv_modes(text: str) -> list[str]:
    vals: list[str] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        if p not in {"dir_only", "time_only", "dir_plus_time"}:
            raise ValueError(f"Unsupported score_mode={p!r}")
        vals.append(p)
    if not vals:
        raise ValueError(f"Empty mode list: {text!r}")
    return vals


def parse_gpu_ids(text: str) -> list[str]:
    ids: list[str] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        if not p.isdigit():
            raise ValueError(f"Invalid GPU id: {p!r}")
        ids.append(p)
    if not ids:
        raise ValueError(f"Empty gpu list: {text!r}")
    return ids


def beta_tag(beta: float) -> str:
    raw = f"{beta:.4f}".rstrip("0").rstrip(".")
    return raw.replace("-", "m").replace(".", "p")


def safe_float(v: Any) -> float | None:
    try:
        if v is None:
            return None
        if isinstance(v, str) and v.strip() == "":
            return None
        out = float(v)
        if out != out:
            return None
        return out
    except Exception:
        return None


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def find_row(rows: list[dict[str, str]], model: str, score_mode: str | None = None) -> dict[str, str] | None:
    for row in rows:
        if row.get("model") != model:
            continue
        if score_mode is not None and row.get("score_mode") != score_mode:
            continue
        return row
    return None


def run_complete(run_dir: Path) -> bool:
    required = [
        run_dir / "exp_B_anomaly_metrics.csv",
        run_dir / "exp_D_absolute_offset_metrics.csv",
        run_dir / "exp_C_comparison.csv",
        run_dir / "exp_score_ablation.csv",
        run_dir / "run_summary.json",
    ]
    return all(p.exists() for p in required)


def build_command(args: argparse.Namespace, task: GridTask, b1_ckpt: Path, b2_ckpt: Path, b3_ckpt: Path) -> list[str]:
    cmd = [
        args.python_bin,
        str(MAIN_PY),
        "--dataset-root",
        str(args.dataset_root),
        "--results-dir",
        str(task.run_dir),
        "--seed",
        str(args.seed),
        "--device",
        str(args.device),
        "--nfa-checkpoint",
        str(args.nfa_checkpoint),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--num-workers",
        str(args.num_workers),
        "--log-every-batches",
        str(args.log_every_batches),
        "--b2-encoder",
        str(args.b2_encoder),
        "--beta",
        str(task.beta),
        "--anomaly-score-mode",
        task.score_mode,
        "--exp-c-eval-split",
        "val",
        "--score-ablation-eval-split",
        "val",
        "--baseline-ckpt-dir",
        str(args.baseline_ckpt_dir),
        "--b1-checkpoint",
        str(b1_ckpt),
        "--b2-checkpoint",
        str(b2_ckpt),
        "--b3-checkpoint",
        str(b3_ckpt),
        "--reuse-baselines",
        "--reuse-baselines-strict",
    ]
    if args.nfa_history_len > 0:
        cmd.extend(["--nfa-history-len", str(args.nfa_history_len)])
    return cmd


def run_task(
    args: argparse.Namespace,
    task: GridTask,
    gpu_id: str,
    b1_ckpt: Path,
    b2_ckpt: Path,
    b3_ckpt: Path,
) -> dict[str, Any]:
    task.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = task.run_dir / "runner.log"

    if args.skip_existing and run_complete(task.run_dir):
        return {
            "task_id": task.task_id,
            "run_name": task.run_name,
            "beta": task.beta,
            "score_mode": task.score_mode,
            "gpu_id": gpu_id,
            "status": "skipped_existing",
            "returncode": 0,
            "elapsed_sec": 0.0,
            "log_path": str(log_path),
        }

    cmd = build_command(args=args, task=task, b1_ckpt=b1_ckpt, b2_ckpt=b2_ckpt, b3_ckpt=b3_ckpt)
    if args.dry_run:
        with log_path.open("w", encoding="utf-8") as f:
            f.write("DRY RUN\n")
            f.write(" ".join(cmd) + "\n")
        return {
            "task_id": task.task_id,
            "run_name": task.run_name,
            "beta": task.beta,
            "score_mode": task.score_mode,
            "gpu_id": gpu_id,
            "status": "dry_run",
            "returncode": 0,
            "elapsed_sec": 0.0,
            "log_path": str(log_path),
        }

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env.setdefault("KMP_USE_SHM", "0")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    start = time.time()
    with log_path.open("w", encoding="utf-8") as f:
        f.write("CMD: " + " ".join(cmd) + "\n\n")
        f.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
        )
    elapsed = time.time() - start
    return {
        "task_id": task.task_id,
        "run_name": task.run_name,
        "beta": task.beta,
        "score_mode": task.score_mode,
        "gpu_id": gpu_id,
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "log_path": str(log_path),
    }


def extract_metrics(run_dir: Path, beta: float, score_mode: str, weights: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "run_dir": str(run_dir),
        "beta": beta,
        "score_mode": score_mode,
    }

    score_path = run_dir / "exp_score_ablation.csv"
    b_path = run_dir / "exp_B_anomaly_metrics.csv"
    d_path = run_dir / "exp_D_absolute_offset_metrics.csv"
    c_path = run_dir / "exp_C_comparison.csv"
    if not (score_path.exists() and b_path.exists() and d_path.exists() and c_path.exists()):
        out["metrics_status"] = "missing_files"
        return out

    score_rows = read_rows(score_path)
    b_rows = read_rows(b_path)
    d_rows = read_rows(d_path)
    c_rows = read_rows(c_path)

    nfa_score_row = find_row(score_rows, model="NFA-ODE", score_mode="dir_only")
    nfa_b_row = find_row(b_rows, model="NFA-ODE")
    nfa_d_row = find_row(d_rows, model="NFA-ODE")
    nfa_c_row = find_row(c_rows, model="NFA-ODE")
    if not all([nfa_score_row, nfa_b_row, nfa_d_row, nfa_c_row]):
        out["metrics_status"] = "missing_nfa_rows"
        return out

    nfa_dir_auprc = safe_float(nfa_score_row.get("eval_auprc"))
    nfa_b_index = safe_float(nfa_b_row.get("timing_only_sensitivity_index"))
    nfa_d_index = safe_float(nfa_d_row.get("abs_offset_sensitivity_index"))
    nfa_macro_f1 = safe_float(nfa_c_row.get("macro_f1"))
    if None in (nfa_dir_auprc, nfa_b_index, nfa_d_index, nfa_macro_f1):
        out["metrics_status"] = "bad_nfa_values"
        return out

    baseline_dir_auprc = [
        safe_float(r.get("eval_auprc"))
        for r in score_rows
        if r.get("model") != "NFA-ODE" and r.get("score_mode") == "dir_only"
    ]
    baseline_b_index = [safe_float(r.get("timing_only_sensitivity_index")) for r in b_rows if r.get("model") != "NFA-ODE"]
    baseline_d_index = [safe_float(r.get("abs_offset_sensitivity_index")) for r in d_rows if r.get("model") != "NFA-ODE"]
    baseline_macro_f1 = [safe_float(r.get("macro_f1")) for r in c_rows if r.get("model") != "NFA-ODE"]

    best_baseline_dir_auprc = max([x for x in baseline_dir_auprc if x is not None], default=None)
    best_baseline_b_index = max([x for x in baseline_b_index if x is not None], default=None)
    best_baseline_d_index = max([x for x in baseline_d_index if x is not None], default=None)
    best_baseline_macro_f1 = max([x for x in baseline_macro_f1 if x is not None], default=None)

    gap_dir = None if best_baseline_dir_auprc is None else nfa_dir_auprc - best_baseline_dir_auprc
    gap_b = None if best_baseline_b_index is None else nfa_b_index - best_baseline_b_index
    gap_d = None if best_baseline_d_index is None else nfa_d_index - best_baseline_d_index
    gap_macro = None if best_baseline_macro_f1 is None else nfa_macro_f1 - best_baseline_macro_f1

    composite = (
        weights["auprc"] * nfa_dir_auprc
        + weights["b_index"] * nfa_b_index
        + weights["d_index"] * nfa_d_index
        + weights["macro_f1"] * nfa_macro_f1
    )
    dominance = (
        (gap_dir if gap_dir is not None else 0.0)
        + (gap_b if gap_b is not None else 0.0)
        + (gap_d if gap_d is not None else 0.0)
        + (gap_macro if gap_macro is not None else 0.0)
    ) / 4.0
    beats_all = int(
        (gap_dir is not None and gap_dir >= 0.0)
        and (gap_b is not None and gap_b >= 0.0)
        and (gap_d is not None and gap_d >= 0.0)
        and (gap_macro is not None and gap_macro >= 0.0)
    )

    out.update(
        {
            "metrics_status": "ok",
            "nfa_dir_only_auprc": nfa_dir_auprc,
            "nfa_B_timing_sensitivity_index": nfa_b_index,
            "nfa_D_abs_offset_sensitivity_index": nfa_d_index,
            "nfa_macro_f1": nfa_macro_f1,
            "best_baseline_dir_only_auprc": best_baseline_dir_auprc,
            "best_baseline_B_timing_sensitivity_index": best_baseline_b_index,
            "best_baseline_D_abs_offset_sensitivity_index": best_baseline_d_index,
            "best_baseline_macro_f1": best_baseline_macro_f1,
            "gap_dir_only_auprc": gap_dir,
            "gap_B_timing_sensitivity_index": gap_b,
            "gap_D_abs_offset_sensitivity_index": gap_d,
            "gap_macro_f1": gap_macro,
            "composite_score": composite,
            "dominance_score": dominance,
            "beats_all_baselines": beats_all,
        }
    )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-1 grid search (beta x anomaly_score_mode) on valid split.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/data/Code/cooling/new_repo_opt/results_stage1_grid"),
    )
    parser.add_argument(
        "--nfa-checkpoint",
        type=Path,
        default=Path("/data/Code/cooling/results/nfa_npz_retrain_h10_logits_prior/best_model.pt"),
    )
    parser.add_argument("--nfa-history-len", type=int, default=-1)
    parser.add_argument(
        "--baseline-ckpt-dir",
        type=Path,
        default=Path("/data/Code/cooling/new_repo_opt/results_dir_only/baseline_ckpts"),
    )
    parser.add_argument("--gpu-ids", type=str, default="0,2", help="Comma-separated physical GPU ids.")
    parser.add_argument("--betas", type=str, default="0.01,0.02,0.03,0.05,0.08")
    parser.add_argument("--score-modes", type=str, default="dir_only,time_only,dir_plus_time")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--b2-encoder", type=str, choices=["gru", "transformer"], default="gru")
    parser.add_argument("--seed", type=int, default=20260221)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-every-batches", type=int, default=10)
    parser.add_argument("--python-bin", type=str, default="python")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--w-auprc", type=float, default=0.35)
    parser.add_argument("--w-b-index", type=float, default=0.30)
    parser.add_argument("--w-d-index", type=float, default=0.25)
    parser.add_argument("--w-macro-f1", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not MAIN_PY.exists():
        raise FileNotFoundError(f"main.py not found: {MAIN_PY}")
    if not args.dataset_root.exists():
        raise FileNotFoundError(f"dataset root not found: {args.dataset_root}")
    if not args.nfa_checkpoint.exists():
        raise FileNotFoundError(f"NFA checkpoint not found: {args.nfa_checkpoint}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    runs_root = args.output_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    b1_ckpt = args.baseline_ckpt_dir / "b1_semimarkov.pt"
    b2_ckpt = args.baseline_ckpt_dir / "b2_discrete.pt"
    b3_ckpt = args.baseline_ckpt_dir / "b3_naiveode.pt"
    missing_ckpts = [str(p) for p in (b1_ckpt, b2_ckpt, b3_ckpt) if not p.exists()]
    if missing_ckpts:
        missing_text = "\n".join(missing_ckpts)
        raise FileNotFoundError(
            "Missing baseline checkpoints. This stage-1 script assumes no baseline retraining.\n"
            f"Please prepare/reuse checkpoints first:\n{missing_text}"
        )

    gpu_ids = parse_gpu_ids(args.gpu_ids)
    betas = parse_csv_floats(args.betas)
    score_modes = parse_csv_modes(args.score_modes)
    weights = {
        "auprc": args.w_auprc,
        "b_index": args.w_b_index,
        "d_index": args.w_d_index,
        "macro_f1": args.w_macro_f1,
    }
    w_sum = sum(weights.values())
    if abs(w_sum - 1.0) > 1e-9:
        raise ValueError(f"Ranking weights must sum to 1.0, got {w_sum:.6f}")

    tasks: list[GridTask] = []
    task_id = 0
    for beta in betas:
        for mode in score_modes:
            run_name = f"beta_{beta_tag(beta)}__mode_{mode}"
            run_dir = runs_root / run_name
            tasks.append(GridTask(task_id=task_id, beta=beta, score_mode=mode, run_dir=run_dir, run_name=run_name))
            task_id += 1

    manifest_meta = {
        "dataset_root": str(args.dataset_root),
        "output_root": str(args.output_root),
        "nfa_checkpoint": str(args.nfa_checkpoint),
        "baseline_ckpt_dir": str(args.baseline_ckpt_dir),
        "gpu_ids": gpu_ids,
        "betas": betas,
        "score_modes": score_modes,
        "weights": weights,
        "created_at_epoch": time.time(),
        "task_count": len(tasks),
    }
    with (args.output_root / "grid_search_config.json").open("w", encoding="utf-8") as f:
        json.dump(manifest_meta, f, ensure_ascii=False, indent=2)

    print(f"[grid] total tasks={len(tasks)} on GPUs={gpu_ids}", flush=True)
    gpu_task_buckets: dict[str, list[GridTask]] = {g: [] for g in gpu_ids}
    for idx, t in enumerate(tasks):
        gpu_task_buckets[gpu_ids[idx % len(gpu_ids)]].append(t)

    execution_rows: list[dict[str, Any]] = []
    lock = threading.Lock()

    def worker(gpu_id: str, assigned: list[GridTask]) -> None:
        for t in assigned:
            print(f"[grid][gpu={gpu_id}] start task={t.task_id} beta={t.beta} mode={t.score_mode}", flush=True)
            row = run_task(
                args=args,
                task=t,
                gpu_id=gpu_id,
                b1_ckpt=b1_ckpt,
                b2_ckpt=b2_ckpt,
                b3_ckpt=b3_ckpt,
            )
            with lock:
                execution_rows.append(row)
            print(
                f"[grid][gpu={gpu_id}] done task={t.task_id} status={row['status']} "
                f"elapsed_sec={row['elapsed_sec']:.1f}",
                flush=True,
            )

    threads: list[threading.Thread] = []
    for gpu in gpu_ids:
        th = threading.Thread(target=worker, args=(gpu, gpu_task_buckets[gpu]), daemon=False)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()

    execution_rows.sort(key=lambda x: int(x["task_id"]))
    execution_csv = args.output_root / "grid_execution_manifest.csv"
    write_csv(
        execution_csv,
        execution_rows,
        fieldnames=[
            "task_id",
            "run_name",
            "beta",
            "score_mode",
            "gpu_id",
            "status",
            "returncode",
            "elapsed_sec",
            "log_path",
        ],
    )

    metric_rows: list[dict[str, Any]] = []
    for t in tasks:
        metric_rows.append(extract_metrics(run_dir=t.run_dir, beta=t.beta, score_mode=t.score_mode, weights=weights))

    ok_rows = [r for r in metric_rows if r.get("metrics_status") == "ok"]
    ok_rows.sort(key=lambda r: (float(r["composite_score"]), float(r["dominance_score"])), reverse=True)
    for rank, row in enumerate(ok_rows, start=1):
        row["rank"] = rank

    ranking_csv = args.output_root / "grid_ranking.csv"
    all_rows_for_csv = ok_rows + [r for r in metric_rows if r.get("metrics_status") != "ok"]
    fieldnames = [
        "rank",
        "beta",
        "score_mode",
        "run_dir",
        "metrics_status",
        "nfa_dir_only_auprc",
        "nfa_B_timing_sensitivity_index",
        "nfa_D_abs_offset_sensitivity_index",
        "nfa_macro_f1",
        "best_baseline_dir_only_auprc",
        "best_baseline_B_timing_sensitivity_index",
        "best_baseline_D_abs_offset_sensitivity_index",
        "best_baseline_macro_f1",
        "gap_dir_only_auprc",
        "gap_B_timing_sensitivity_index",
        "gap_D_abs_offset_sensitivity_index",
        "gap_macro_f1",
        "beats_all_baselines",
        "composite_score",
        "dominance_score",
    ]
    for row in all_rows_for_csv:
        row.setdefault("rank", "")
    write_csv(ranking_csv, all_rows_for_csv, fieldnames=fieldnames)

    summary = {
        "config": manifest_meta,
        "execution_manifest_csv": str(execution_csv),
        "ranking_csv": str(ranking_csv),
        "num_execution_rows": len(execution_rows),
        "num_metrics_ok": len(ok_rows),
        "num_metrics_failed": len(metric_rows) - len(ok_rows),
        "best_run": ok_rows[0] if ok_rows else None,
    }
    with (args.output_root / "grid_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[grid] execution manifest: {execution_csv}", flush=True)
    print(f"[grid] ranking: {ranking_csv}", flush=True)
    print(f"[grid] summary: {args.output_root / 'grid_summary.json'}", flush=True)
    if ok_rows:
        best = ok_rows[0]
        print(
            "[grid] best run => "
            f"beta={best['beta']} mode={best['score_mode']} "
            f"composite={best['composite_score']:.6f} dominance={best['dominance_score']:.6f} "
            f"beats_all_baselines={best['beats_all_baselines']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
