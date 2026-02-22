#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_new_dataset.py
===================

Test AJ-MIMO probability-head model on DC data.

Primary usage for your custom loose-split dataset:
python3 test_new_dataset.py \
  --dataset-root /data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38 \
  --split test_negative \
  --checkpoint /path/to/best_model.pt
"""

import argparse
import glob
import os
import sys
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch


def maybe_import_torchdiffeq() -> None:
    """Try importing torchdiffeq; fallback to a tiny Euler integrator if missing."""
    try:
        import torchdiffeq  # noqa: F401
    except ImportError:
        import types

        def _simple_odeint(func, y0, t, rtol=None, atol=None, method=None):
            if isinstance(t, torch.Tensor):
                t0, t1 = t[0], t[-1]
            else:
                t0, t1 = t
            dt = t1 - t0
            f0 = func(t0, y0)
            return torch.stack([y0, y0 + f0 * dt], dim=0)

        torchdiffeq_stub = types.SimpleNamespace(
            odeint=_simple_odeint, odeint_adjoint=_simple_odeint
        )
        sys.modules["torchdiffeq"] = torchdiffeq_stub


def append_project_path() -> None:
    """Append current project root so aj_ode can be imported."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.append(current_dir)


def _compute_dt(t: np.ndarray) -> np.ndarray:
    if len(t) >= 2:
        dt = np.diff(t, prepend=t[0]).astype(np.float32)
        dt[0] = dt[1] if dt[1] > 0 else 1e-3
    elif len(t) == 1:
        dt = np.array([1e-3], dtype=np.float32)
    else:
        dt = np.zeros((0,), dtype=np.float32)
    dt[dt <= 0] = 1e-6
    return dt


def load_npz_sample(
    npz_path: str,
    sensor_start: int = 2,
    sensor_end: int = 9,
    seq_stride: int = 1,
    max_seq_len: int = 0,
) -> Dict:
    arr = np.load(npz_path)
    required = {"t", "sensors", "state"}
    missing = sorted(required - set(arr.files))
    if missing:
        raise RuntimeError(f"NPZ missing keys {missing}: {npz_path}")

    t = arr["t"].astype(np.float32)
    sensors = arr["sensors"].astype(np.float32)
    raw_states = arr["state"].astype(np.int64)
    changed_idx = arr["changed_idx"].astype(np.int64) if "changed_idx" in arr.files else np.zeros((0,), dtype=np.int64)
    trans_loose_neg_mask = (
        arr["trans_loose_neg_mask"].astype(bool)
        if "trans_loose_neg_mask" in arr.files
        else np.zeros((len(changed_idx),), dtype=bool)
    )

    stride = max(1, int(seq_stride))
    if stride > 1:
        t = t[::stride]
        sensors = sensors[::stride]
        raw_states = raw_states[::stride]
        if len(changed_idx) > 0:
            changed_idx = changed_idx // stride
            valid_evt = (changed_idx > 0) & (changed_idx < len(t))
            changed_idx = changed_idx[valid_evt]
            trans_loose_neg_mask = trans_loose_neg_mask[valid_evt]

    if max_seq_len > 0:
        t = t[:max_seq_len]
        sensors = sensors[:max_seq_len]
        raw_states = raw_states[:max_seq_len]
        if len(changed_idx) > 0:
            valid_evt = changed_idx < max_seq_len
            changed_idx = changed_idx[valid_evt]
            trans_loose_neg_mask = trans_loose_neg_mask[valid_evt]
    if sensors.ndim != 2:
        raise RuntimeError(f"Invalid sensors shape in {npz_path}: {sensors.shape}")

    feature_start = max(0, sensor_start - 1)
    feature_end = min(sensors.shape[1], sensor_end)
    if feature_start >= feature_end:
        raise RuntimeError(
            f"Invalid feature slice [{feature_start}:{feature_end}] for sensors shape {sensors.shape}"
        )

    return {
        "path": npz_path,
        "t": t,
        "x": sensors[:, feature_start:feature_end],
        "y": sensors[:, :1],
        "dt": _compute_dt(t),
        "raw_states": raw_states,
        "changed_idx": changed_idx,
        "trans_loose_neg_mask": trans_loose_neg_mask,
    }


def load_zip_sample(
    zip_path: str,
    sensor_start: int = 2,
    sensor_end: int = 9,
    seq_stride: int = 1,
    max_seq_len: int = 0,
) -> Dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = None
        for name in zf.namelist():
            if name.lower().endswith(".csv"):
                csv_name = name
                break
        if csv_name is None:
            raise RuntimeError(f"No CSV found in {zip_path}")
        with zf.open(csv_name) as f:
            df = pd.read_csv(f)

    t = df["t"].astype(float).values.astype(np.float32)
    x = df[[f"Sensor {i}" for i in range(sensor_start, sensor_end + 1)]].astype(float).values.astype(np.float32)
    y = df[["Sensor 1"]].astype(float).values.astype(np.float32)
    raw_states = df["State"].astype(int).values.astype(np.int64)
    stride = max(1, int(seq_stride))
    if stride > 1:
        t = t[::stride]
        x = x[::stride]
        y = y[::stride]
        raw_states = raw_states[::stride]
    if max_seq_len > 0:
        t = t[:max_seq_len]
        x = x[:max_seq_len]
        y = y[:max_seq_len]
        raw_states = raw_states[:max_seq_len]

    return {
        "path": zip_path,
        "t": t,
        "x": x,
        "y": y,
        "dt": _compute_dt(t),
        "raw_states": raw_states,
        "changed_idx": np.zeros((0,), dtype=np.int64),
        "trans_loose_neg_mask": np.zeros((0,), dtype=bool),
    }


def load_sample(path: str, sensor_start: int, sensor_end: int, seq_stride: int, max_seq_len: int) -> Dict:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        return load_npz_sample(
            path,
            sensor_start=sensor_start,
            sensor_end=sensor_end,
            seq_stride=seq_stride,
            max_seq_len=max_seq_len,
        )
    if ext == ".zip":
        return load_zip_sample(
            path,
            sensor_start=sensor_start,
            sensor_end=sensor_end,
            seq_stride=seq_stride,
            max_seq_len=max_seq_len,
        )
    raise RuntimeError(f"Unsupported file type: {path}")


def map_states(raw_states: np.ndarray, state_map: Optional[Dict[int, int]]) -> Tuple[Optional[np.ndarray], Optional[Dict[int, int]]]:
    if state_map is not None:
        unknown = sorted(set(int(s) for s in np.unique(raw_states)) - set(int(k) for k in state_map.keys()))
        if unknown:
            return None, None
        mapped = np.array([state_map[int(s)] for s in raw_states], dtype=np.int64)
        return mapped, None

    uniq = sorted(int(s) for s in np.unique(raw_states))
    local_map = {s: i for i, s in enumerate(uniq)}
    mapped = np.array([local_map[int(s)] for s in raw_states], dtype=np.int64)
    return mapped, local_map


def build_model(
    num_states: int,
    k_in: int,
    k_out: int,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    k_h: int,
    state_emb_dim: int,
    ode_scheme: str,
):
    from aj_ode.model_aj import AJ_MIMO

    odes_para = []
    for idx in range(num_states):
        odes_para.append({
            "name": f"state-{idx}",
            "cell": "gru",
            "y_type": ["d"],
            "state_emb_dim": state_emb_dim,
        })

    return AJ_MIMO(
        ode_nums=num_states,
        layers=1,
        k_in=k_in,
        k_out=k_out,
        k_h=k_h,
        y_mean=y_mean,
        y_std=y_std,
        odes_para=odes_para,
        ode_2order=False,
        transformations=None,
        state_transformation_predictor=None,
        Ly_share=False,
        scheme=ode_scheme,
        dropout=0.0,
        cell_type="merge",
    )


def evaluate_one_sample(
    sample: Dict,
    mapped_states_np: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    history_len: int,
) -> Dict[str, float]:
    x_np = sample["x"]
    y_np = sample["y"]
    dt_np = sample["dt"]
    changed_idx = sample["changed_idx"]
    neg_mask_all = sample["trans_loose_neg_mask"]

    x = torch.tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
    y = torch.tensor(y_np, dtype=torch.float32, device=device).unsqueeze(0)
    dt = torch.tensor(dt_np, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(-1)
    states = torch.tensor(mapped_states_np, dtype=torch.long, device=device).unsqueeze(0).unsqueeze(-1)

    seq_len = x.shape[1]
    history_len = min(history_len, max(1, seq_len // 2))
    if history_len >= seq_len:
        return {
            "ok": 0.0,
            "n_events": 0.0,
            "n_neg_events": 0.0,
            "trans_correct": 0.0,
            "neg_trans_correct": 0.0,
            "sum_true_prob": 0.0,
            "sum_neg_true_prob": 0.0,
            "sum_tau_abs_err": 0.0,
            "sum_neg_tau_abs_err": 0.0,
            "n_true_prob": 0.0,
            "n_neg_true_prob": 0.0,
            "n_tau_abs_err": 0.0,
            "n_neg_tau_abs_err": 0.0,
        }

    with torch.no_grad():
        posterior = model.forward_posterior(
            in_x=x[:, :history_len, :],
            inputs=torch.cat([x[:, :history_len, :], y[:, :history_len, :]], dim=-1),
            aj_states=states[:, :history_len, :],
            dt=dt[:, :history_len, :],
        )
        state0 = posterior["states"][:, -1]
        pred = model.forward_prediction(
            inputs=x[:, history_len:, :],
            state0=state0,
            aj_states=states[:, history_len:, :],
            dt=dt[:, history_len:, :],
        )

    trans_probs = pred.get("trans_probs")
    tau_params = pred.get("tau_params")
    if trans_probs is None or tau_params is None:
        return {
            "ok": 0.0,
            "n_events": 0.0,
            "n_neg_events": 0.0,
            "trans_correct": 0.0,
            "neg_trans_correct": 0.0,
            "sum_true_prob": 0.0,
            "sum_neg_true_prob": 0.0,
            "sum_tau_abs_err": 0.0,
            "sum_neg_tau_abs_err": 0.0,
            "n_true_prob": 0.0,
            "n_neg_true_prob": 0.0,
            "n_tau_abs_err": 0.0,
            "n_neg_tau_abs_err": 0.0,
        }

    if len(changed_idx) == 0:
        return {
            "ok": 1.0,
            "n_events": 0.0,
            "n_neg_events": 0.0,
            "trans_correct": 0.0,
            "neg_trans_correct": 0.0,
            "sum_true_prob": 0.0,
            "sum_neg_true_prob": 0.0,
            "sum_tau_abs_err": 0.0,
            "sum_neg_tau_abs_err": 0.0,
            "n_true_prob": 0.0,
            "n_neg_true_prob": 0.0,
            "n_tau_abs_err": 0.0,
            "n_neg_tau_abs_err": 0.0,
        }

    valid_event_mask = (changed_idx >= history_len) & (changed_idx < seq_len)
    if not np.any(valid_event_mask):
        return {
            "ok": 1.0,
            "n_events": 0.0,
            "n_neg_events": 0.0,
            "trans_correct": 0.0,
            "neg_trans_correct": 0.0,
            "sum_true_prob": 0.0,
            "sum_neg_true_prob": 0.0,
            "sum_tau_abs_err": 0.0,
            "sum_neg_tau_abs_err": 0.0,
            "n_true_prob": 0.0,
            "n_neg_true_prob": 0.0,
            "n_tau_abs_err": 0.0,
            "n_neg_tau_abs_err": 0.0,
        }

    valid_changed = changed_idx[valid_event_mask]
    neg_mask = neg_mask_all[valid_event_mask] if len(neg_mask_all) == len(changed_idx) else np.zeros_like(valid_changed, dtype=bool)
    fut_idx = valid_changed - history_len
    gt_next = mapped_states_np[valid_changed]

    probs_at_event = trans_probs[0, fut_idx, :]
    gt_next_t = torch.tensor(gt_next, dtype=torch.long, device=probs_at_event.device)
    pred_next = probs_at_event.argmax(dim=-1)
    correct_mask = pred_next == gt_next_t
    true_prob = probs_at_event.gather(dim=1, index=gt_next_t.unsqueeze(-1)).squeeze(-1)

    prev_changed = np.concatenate([np.array([0], dtype=np.int64), changed_idx[:-1]])
    tau_true_all = np.array([float(sample["dt"][s:e].sum()) for s, e in zip(prev_changed, changed_idx)], dtype=np.float32)
    tau_true = torch.tensor(tau_true_all[valid_event_mask], dtype=torch.float32, device=probs_at_event.device)

    tau_event_params = tau_params[0, fut_idx, :]
    kappa = tau_event_params[:, 0].clamp_min(1e-6)
    lam = tau_event_params[:, 1].clamp_min(1e-6)
    tau_expect = lam * torch.exp(torch.lgamma(torch.ones_like(kappa) + 1.0 / kappa))
    tau_abs_err = (tau_expect - tau_true).abs()

    prob_finite = torch.isfinite(true_prob)
    tau_finite = torch.isfinite(tau_abs_err)
    neg_t = torch.tensor(neg_mask, dtype=torch.bool, device=probs_at_event.device)
    neg_count = int(neg_t.sum().item())
    neg_correct = int(correct_mask[neg_t].sum().item()) if neg_count > 0 else 0
    neg_prob_finite = prob_finite & neg_t
    neg_tau_finite = tau_finite & neg_t

    true_prob_safe = torch.nan_to_num(true_prob, nan=0.0, posinf=0.0, neginf=0.0)
    tau_abs_err_safe = torch.nan_to_num(tau_abs_err, nan=0.0, posinf=0.0, neginf=0.0)
    neg_true_prob_sum = float(true_prob_safe[neg_prob_finite].sum().item())
    neg_tau_abs_err_sum = float(tau_abs_err_safe[neg_tau_finite].sum().item())

    return {
        "ok": 1.0,
        "n_events": float(len(valid_changed)),
        "n_neg_events": float(neg_count),
        "trans_correct": float(correct_mask.sum().item()),
        "neg_trans_correct": float(neg_correct),
        "sum_true_prob": float(true_prob_safe[prob_finite].sum().item()),
        "sum_neg_true_prob": neg_true_prob_sum,
        "sum_tau_abs_err": float(tau_abs_err_safe[tau_finite].sum().item()),
        "sum_neg_tau_abs_err": neg_tau_abs_err_sum,
        "n_true_prob": float(prob_finite.sum().item()),
        "n_neg_true_prob": float(neg_prob_finite.sum().item()),
        "n_tau_abs_err": float(tau_finite.sum().item()),
        "n_neg_tau_abs_err": float(neg_tau_finite.sum().item()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test AJ-MIMO on DC loose dataset or single sample")
    parser.add_argument("--sample", type=str, default="", help="Single .npz or .zip sample path")
    parser.add_argument("--zip", type=str, default="", help="Deprecated alias of --sample")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38",
        help="Dataset root containing train/val/test_negative",
    )
    parser.add_argument("--split", type=str, default="test_negative", help="Split name under dataset-root")
    parser.add_argument("--max-files", type=int, default=0, help="Use only first N files in split (0=all)")
    parser.add_argument("--history-len", type=int, default=10, help="History length for posterior init")
    parser.add_argument("--sensor-start", type=int, default=2, help="Feature sensor start index")
    parser.add_argument("--sensor-end", type=int, default=9, help="Feature sensor end index")
    parser.add_argument("--seq-stride", type=int, default=1, help="Subsample sequence by taking every N-th step")
    parser.add_argument("--max-seq-len", type=int, default=0, help="Truncate each sequence to first N steps (0=all)")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional model checkpoint path")
    parser.add_argument("--k-h", dest="k_h", type=int, default=None, help="Model hidden dim (default from ckpt or 20)")
    parser.add_argument("--state-emb-dim", type=int, default=None, help="State embedding dim (default from ckpt or 8)")
    parser.add_argument("--ode-scheme", type=str, default=None, help="ODE scheme (default from ckpt or euler)")
    parser.add_argument("--cuda", action="store_true", help="Use CUDA when available")
    parser.add_argument("--verbose", action="store_true", help="Print per-file details")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.sample and args.zip:
        args.sample = args.zip

    maybe_import_torchdiffeq()
    append_project_path()

    if args.sample:
        files = [args.sample]
    else:
        split_dir = os.path.join(args.dataset_root, args.split)
        files = sorted(glob.glob(os.path.join(split_dir, "**", "*.npz"), recursive=True))
        if not files:
            raise RuntimeError(f"No npz files found in split dir: {split_dir}")
    if args.max_files > 0:
        files = files[:args.max_files]

    checkpoint = None
    checkpoint_state_map: Optional[Dict[int, int]] = None
    ckpt_args: Dict = {}
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        if isinstance(checkpoint, dict):
            raw_state_map = checkpoint.get("state_map", None)
            if isinstance(raw_state_map, dict):
                checkpoint_state_map = {int(k): int(v) for k, v in raw_state_map.items()}
            raw_ckpt_args = checkpoint.get("args", {})
            if isinstance(raw_ckpt_args, dict):
                ckpt_args = raw_ckpt_args

    k_h = int(args.k_h if args.k_h is not None else ckpt_args.get("k_h", 20))
    state_emb_dim = int(args.state_emb_dim if args.state_emb_dim is not None else ckpt_args.get("state_emb_dim", 8))
    ode_scheme = str(args.ode_scheme if args.ode_scheme is not None else ckpt_args.get("ode_scheme", "euler"))

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print(f"[runtime] device={device}, files={len(files)}, split={args.split}")
    if checkpoint_state_map is not None:
        print(f"[runtime] checkpoint_state_map_size={len(checkpoint_state_map)}")

    model = None
    loaded_ckpt = False
    model_states = -1
    processed = 0
    skipped_unknown = 0
    agg = {
        "ok": 0.0,
        "n_events": 0.0,
        "n_neg_events": 0.0,
        "trans_correct": 0.0,
        "neg_trans_correct": 0.0,
        "sum_true_prob": 0.0,
        "sum_neg_true_prob": 0.0,
        "sum_tau_abs_err": 0.0,
        "sum_neg_tau_abs_err": 0.0,
        "n_true_prob": 0.0,
        "n_neg_true_prob": 0.0,
        "n_tau_abs_err": 0.0,
        "n_neg_tau_abs_err": 0.0,
    }

    for i, p in enumerate(files, 1):
        sample = load_sample(
            p,
            sensor_start=args.sensor_start,
            sensor_end=args.sensor_end,
            seq_stride=args.seq_stride,
            max_seq_len=args.max_seq_len,
        )
        mapped_states, local_map = map_states(sample["raw_states"], checkpoint_state_map)
        if mapped_states is None:
            skipped_unknown += 1
            if args.verbose:
                print(f"[skip] unknown states for checkpoint map: {p}")
            continue

        curr_states = len(checkpoint_state_map) if checkpoint_state_map is not None else len(local_map)
        if model is None or (checkpoint is None and curr_states != model_states):
            y_np = sample["y"]
            y_mean = y_np.mean(axis=0)
            y_std = y_np.std(axis=0) + 1e-6
            model = build_model(
                num_states=curr_states,
                k_in=sample["x"].shape[-1],
                k_out=sample["y"].shape[-1],
                y_mean=y_mean,
                y_std=y_std,
                k_h=k_h,
                state_emb_dim=state_emb_dim,
                ode_scheme=ode_scheme,
            )
            if checkpoint is not None and isinstance(checkpoint, dict) and "model_state" in checkpoint and not loaded_ckpt:
                model.load_state_dict(checkpoint["model_state"], strict=True)
                loaded_ckpt = True
            model = model.to(device)
            model.eval()
            model_states = curr_states

        metrics = evaluate_one_sample(
            sample=sample,
            mapped_states_np=mapped_states,
            model=model,
            device=device,
            history_len=args.history_len,
        )
        for k in agg.keys():
            agg[k] += metrics[k]
        processed += 1

        if args.verbose:
            print(
                f"[{i}/{len(files)}] {p} "
                f"events={int(metrics['n_events'])} neg_events={int(metrics['n_neg_events'])}"
            )

    if processed == 0:
        raise RuntimeError("No files processed successfully.")

    trans_n = max(1.0, agg["n_events"])
    neg_n = max(1.0, agg["n_neg_events"])
    prob_n = max(1.0, agg["n_true_prob"])
    neg_prob_n = max(1.0, agg["n_neg_true_prob"])
    tau_n = max(1.0, agg["n_tau_abs_err"])
    neg_tau_n = max(1.0, agg["n_neg_tau_abs_err"])
    print("=== Negative Split Test Summary ===")
    print(f"processed_files={processed}, skipped_unknown_states={skipped_unknown}")
    print(f"transition_events={int(agg['n_events'])}, negative_events={int(agg['n_neg_events'])}")
    print(
        f"finite_prob_samples={int(agg['n_true_prob'])}, finite_neg_prob_samples={int(agg['n_neg_true_prob'])}, "
        f"finite_tau_samples={int(agg['n_tau_abs_err'])}, finite_neg_tau_samples={int(agg['n_neg_tau_abs_err'])}"
    )
    print(f"transition_acc={agg['trans_correct'] / trans_n:.4f}")
    print(f"negative_transition_acc={agg['neg_trans_correct'] / neg_n:.4f}")
    print(f"avg_true_next_state_prob={agg['sum_true_prob'] / prob_n:.4f}")
    print(f"avg_true_next_state_prob_on_negative={agg['sum_neg_true_prob'] / neg_prob_n:.4f}")
    print(f"tau_mae={agg['sum_tau_abs_err'] / tau_n:.4f}")
    print(f"tau_mae_on_negative={agg['sum_neg_tau_abs_err'] / neg_tau_n:.4f}")


if __name__ == "__main__":
    main()
