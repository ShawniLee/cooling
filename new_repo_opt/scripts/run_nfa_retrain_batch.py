#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
TRAIN_PY = ROOT / "train_with_prob_heads.py"


@dataclass(frozen=True)
class RetrainTask:
    task_id: int
    run_name: str
    run_dir: Path
    history_len: int
    k_h: int
    gamma_trans: float
    gamma_tau: float
    lr: float
    trans_prior_alpha: float


def parse_csv_ints(text: str) -> list[int]:
    vals: list[int] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        vals.append(int(p))
    if not vals:
        raise ValueError(f"Empty int list: {text!r}")
    return vals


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
        raise ValueError(f"Empty GPU list: {text!r}")
    return ids


def fmt_float(v: float) -> str:
    return f"{v:g}".replace(".", "p").replace("-", "m")


def run_complete(run_dir: Path) -> bool:
    return (run_dir / "metrics.json").exists() and (run_dir / "best_model.pt").exists()


def build_command(args: argparse.Namespace, task: RetrainTask) -> list[str]:
    cmd = [
        args.python_bin,
        str(TRAIN_PY),
        "--train-dir",
        str(args.train_dir),
        "--val-dir",
        str(args.val_dir),
        "--test-dir",
        str(args.test_dir),
        "--file-pattern",
        args.file_pattern,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--history-len",
        str(task.history_len),
        "--k-h",
        str(task.k_h),
        "--state-emb-dim",
        str(args.state_emb_dim),
        "--ode-scheme",
        args.ode_scheme,
        "--lr",
        str(task.lr),
        "--gamma1",
        str(args.gamma1),
        "--gamma-trans",
        str(task.gamma_trans),
        "--gamma-tau",
        str(task.gamma_tau),
        "--trans-prior-alpha",
        str(task.trans_prior_alpha),
        "--save-dir",
        str(task.run_dir),
        "--log-every",
        str(args.log_every),
        "--save-every",
        str(args.save_every),
        "--cuda",
    ]
    if args.amp:
        cmd.append("--amp")
    if args.max_files > 0:
        cmd.extend(["--max-files", str(args.max_files)])
    if args.seq_stride > 1:
        cmd.extend(["--seq-stride", str(args.seq_stride)])
    if args.max_seq_len > 0:
        cmd.extend(["--max-seq-len", str(args.max_seq_len)])
    if args.disable_trans_prior_init:
        cmd.append("--disable-trans-prior-init")
    return cmd


def safe_float(v: Any) -> float | None:
    try:
        if v is None:
            return None
        out = float(v)
        if out != out:
            return None
        return out
    except Exception:
        return None


def run_one_task(args: argparse.Namespace, task: RetrainTask, gpu_id: str) -> dict[str, Any]:
    task.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = task.run_dir / "runner.log"

    if args.skip_existing and run_complete(task.run_dir):
        return {
            "task_id": task.task_id,
            "run_name": task.run_name,
            "gpu_id": gpu_id,
            "status": "skipped_existing",
            "returncode": 0,
            "elapsed_sec": 0.0,
            "log_path": str(log_path),
        }

    cmd = build_command(args, task)
    if args.dry_run:
        with log_path.open("w", encoding="utf-8") as f:
            f.write("DRY RUN\n")
            f.write(" ".join(cmd) + "\n")
            f.write(f"GPU={gpu_id}\n")
        return {
            "task_id": task.task_id,
            "run_name": task.run_name,
            "gpu_id": gpu_id,
            "status": "dry_run",
            "returncode": 0,
            "elapsed_sec": 0.0,
            "log_path": str(log_path),
        }

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id

    start = time.time()
    with log_path.open("w", encoding="utf-8") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.write(f"CUDA_VISIBLE_DEVICES={gpu_id}\n\n")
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
        "gpu_id": gpu_id,
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "log_path": str(log_path),
    }


def load_metrics(run_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"run_dir": str(run_dir), "metrics_status": "missing"}
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return out
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            m = json.load(f)
    except Exception:
        out["metrics_status"] = "unreadable"
        return out

    best_val_loss = safe_float(m.get("best_val_loss"))
    best_val_trans_acc = safe_float(m.get("best_val_trans_acc"))
    best_val_trans = safe_float(m.get("best_val_trans"))
    best_metric_name = m.get("best_metric_name")
    best_epoch = m.get("best_epoch")
    elapsed = safe_float(m.get("elapsed_seconds"))
    test = m.get("test") if isinstance(m.get("test"), dict) else {}

    out.update(
        {
            "metrics_status": "ok",
            "best_metric_name": best_metric_name,
            "best_val_trans_acc": best_val_trans_acc,
            "best_val_trans": best_val_trans,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "elapsed_seconds": elapsed,
            "test_loss": safe_float(test.get("loss")),
            "test_rmse": safe_float(test.get("rmse")),
            "test_mae": safe_float(test.get("mae")),
            "test_trans_acc": safe_float(test.get("trans_acc")),
        }
    )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch retrain NFA on multiple GPUs (parallel by runs).")

    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38/train"),
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38/val"),
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path("/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38/test_negative"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/data/Code/cooling/results/nfa_retrain_batch"),
    )

    parser.add_argument("--gpu-ids", type=str, default="0,1", help="Comma-separated physical GPU ids.")
    parser.add_argument("--history-lens", type=str, default="10,20")
    parser.add_argument("--k-h-values", type=str, default="10,20")
    parser.add_argument(
        "--gamma2-values",
        type=str,
        default="2,4",
        help="Legacy shared weight list used when gamma-trans-values / gamma-tau-values are not provided.",
    )
    parser.add_argument("--gamma-trans-values", type=str, default="", help="Comma-separated gamma_trans values.")
    parser.add_argument("--gamma-tau-values", type=str, default="", help="Comma-separated gamma_tau values.")
    parser.add_argument("--lr-values", type=str, default="5e-4")
    parser.add_argument("--trans-prior-alpha-values", type=str, default="1,2")

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--state-emb-dim", type=int, default=8)
    parser.add_argument("--ode-scheme", type=str, default="euler")
    parser.add_argument("--gamma1", type=float, default=1.0)
    parser.add_argument("--file-pattern", type=str, default="*.npz")
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--seq-stride", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--disable-trans-prior-init", action="store_true")

    parser.add_argument("--python-bin", type=str, default="python")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not TRAIN_PY.exists():
        raise FileNotFoundError(f"train script not found: {TRAIN_PY}")
    for p in (args.train_dir, args.val_dir, args.test_dir):
        if not p.exists():
            raise FileNotFoundError(f"dataset split not found: {p}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    runs_root = args.output_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    gpu_ids = parse_gpu_ids(args.gpu_ids)
    history_lens = parse_csv_ints(args.history_lens)
    k_h_values = parse_csv_ints(args.k_h_values)
    gamma2_values = parse_csv_floats(args.gamma2_values)
    gamma_trans_values = parse_csv_floats(args.gamma_trans_values) if args.gamma_trans_values.strip() else gamma2_values
    gamma_tau_values = parse_csv_floats(args.gamma_tau_values) if args.gamma_tau_values.strip() else gamma2_values
    lr_values = parse_csv_floats(args.lr_values)
    alpha_values = parse_csv_floats(args.trans_prior_alpha_values)

    tasks: list[RetrainTask] = []
    task_id = 0
    for h, k, gtr, gtau, lr, alpha in itertools.product(
        history_lens, k_h_values, gamma_trans_values, gamma_tau_values, lr_values, alpha_values
    ):
        run_name = (
            f"h{h}_k{k}_gtr_{fmt_float(gtr)}_gtau_{fmt_float(gtau)}_"
            f"lr_{fmt_float(lr)}_a_{fmt_float(alpha)}"
        )
        run_dir = runs_root / run_name
        tasks.append(
            RetrainTask(
                task_id=task_id,
                run_name=run_name,
                run_dir=run_dir,
                history_len=h,
                k_h=k,
                gamma_trans=gtr,
                gamma_tau=gtau,
                lr=lr,
                trans_prior_alpha=alpha,
            )
        )
        task_id += 1

    config = {
        "train_dir": str(args.train_dir),
        "val_dir": str(args.val_dir),
        "test_dir": str(args.test_dir),
        "output_root": str(args.output_root),
        "gpu_ids": gpu_ids,
        "history_lens": history_lens,
        "k_h_values": k_h_values,
        "gamma2_values": gamma2_values,
        "gamma_trans_values": gamma_trans_values,
        "gamma_tau_values": gamma_tau_values,
        "lr_values": lr_values,
        "trans_prior_alpha_values": alpha_values,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "task_count": len(tasks),
        "created_at_epoch": time.time(),
    }
    with (args.output_root / "retrain_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"[retrain] total tasks={len(tasks)} on GPUs={gpu_ids}", flush=True)
    buckets: dict[str, list[RetrainTask]] = {g: [] for g in gpu_ids}
    for idx, t in enumerate(tasks):
        buckets[gpu_ids[idx % len(gpu_ids)]].append(t)

    execution_rows: list[dict[str, Any]] = []
    lock = threading.Lock()

    def worker(gpu_id: str, assigned: list[RetrainTask]) -> None:
        for t in assigned:
            print(f"[retrain][gpu={gpu_id}] start task={t.task_id} {t.run_name}", flush=True)
            row = run_one_task(args=args, task=t, gpu_id=gpu_id)
            with lock:
                execution_rows.append(row)
            print(
                f"[retrain][gpu={gpu_id}] done task={t.task_id} status={row['status']} "
                f"elapsed_sec={row['elapsed_sec']:.1f}",
                flush=True,
            )

    threads: list[threading.Thread] = []
    for gpu_id in gpu_ids:
        th = threading.Thread(target=worker, args=(gpu_id, buckets[gpu_id]), daemon=False)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()

    execution_rows.sort(key=lambda x: int(x["task_id"]))
    execution_csv = args.output_root / "retrain_execution_manifest.csv"
    write_csv(
        execution_csv,
        execution_rows,
        fieldnames=[
            "task_id",
            "run_name",
            "gpu_id",
            "status",
            "returncode",
            "elapsed_sec",
            "log_path",
        ],
    )

    ranking_rows: list[dict[str, Any]] = []
    for t in tasks:
        metric = load_metrics(t.run_dir)
        row = {
            "task_id": t.task_id,
            "run_name": t.run_name,
            "run_dir": str(t.run_dir),
            "history_len": t.history_len,
            "k_h": t.k_h,
            "gamma_trans": t.gamma_trans,
            "gamma_tau": t.gamma_tau,
            "lr": t.lr,
            "trans_prior_alpha": t.trans_prior_alpha,
        }
        row.update(metric)
        ranking_rows.append(row)

    ok_rows = [
        r for r in ranking_rows
        if r.get("metrics_status") == "ok" and r.get("best_val_trans_acc") is not None
    ]
    ok_rows.sort(
        key=lambda r: (
            -float(r["best_val_trans_acc"]),
            float(r["best_val_trans"]) if r.get("best_val_trans") is not None else float("inf"),
            float(r["best_val_loss"]) if r.get("best_val_loss") is not None else float("inf"),
        )
    )
    for rank, r in enumerate(ok_rows, start=1):
        r["rank"] = rank
    for r in ranking_rows:
        r.setdefault("rank", "")

    ranking_csv = args.output_root / "retrain_ranking.csv"
    ranking_rows_sorted = ok_rows + [r for r in ranking_rows if r not in ok_rows]
    write_csv(
        ranking_csv,
        ranking_rows_sorted,
        fieldnames=[
            "rank",
            "task_id",
            "run_name",
            "run_dir",
            "history_len",
            "k_h",
            "gamma_trans",
            "gamma_tau",
            "lr",
            "trans_prior_alpha",
            "metrics_status",
            "best_metric_name",
            "best_val_trans_acc",
            "best_val_trans",
            "best_val_loss",
            "best_epoch",
            "elapsed_seconds",
            "test_loss",
            "test_rmse",
            "test_mae",
            "test_trans_acc",
        ],
    )

    summary = {
        "config": config,
        "execution_manifest_csv": str(execution_csv),
        "ranking_csv": str(ranking_csv),
        "num_execution_rows": len(execution_rows),
        "num_metrics_ok": len(ok_rows),
        "best_run": ok_rows[0] if ok_rows else None,
    }
    with (args.output_root / "retrain_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[retrain] execution manifest: {execution_csv}", flush=True)
    print(f"[retrain] ranking: {ranking_csv}", flush=True)
    print(f"[retrain] summary: {args.output_root / 'retrain_summary.json'}", flush=True)
    if ok_rows:
        print(
            f"[retrain] best run: rank=1 run={ok_rows[0]['run_name']} "
            f"best_val_trans_acc={ok_rows[0]['best_val_trans_acc']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
