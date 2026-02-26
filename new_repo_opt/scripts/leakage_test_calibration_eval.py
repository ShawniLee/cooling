#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leakage diagnostic: calibrate on test and evaluate on the same test split.

This script intentionally performs data-leaking evaluation to answer:
"If calibration is fitted directly on test labels, can metrics become very good?"

Do NOT use the resulting numbers as final reported performance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
NEW_REPO_OPT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(NEW_REPO_OPT_ROOT, ".."))
for p in (NEW_REPO_OPT_ROOT, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from data.loader import load_dc_loose_bundle  # noqa: E402
from models.nfa_ode_seq_wrapper import NFAODESequenceWrapper  # noqa: E402


@dataclass
class BinaryEval:
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    fpr: float
    tpr: float
    tp: int
    fp: int
    tn: int
    fn: int


def _safe_weibull_nll(tau: np.ndarray, tau_params: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    kappa = np.clip(tau_params[:, 0], eps, None)
    lam = np.clip(tau_params[:, 1], eps, None)
    tau = np.clip(tau, eps, None)
    ratio = np.clip(tau / lam, eps, 1e8)
    log_ratio = np.log(ratio)
    pow_term = np.exp(np.clip(kappa * log_ratio, -60.0, 60.0))
    log_pdf = np.log(kappa) - np.log(lam) + (kappa - 1.0) * log_ratio - pow_term
    return np.clip(-log_pdf, -50.0, 100.0)


def _compute_scores(pred: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_next = pred["p_next"]
    s_next = pred["s_next"].astype(np.int64)
    tau = pred["tau"].astype(np.float64)
    tau_params = pred["tau_params"]

    p_obs = p_next[np.arange(len(s_next)), s_next]
    dir_score = -np.log(np.clip(p_obs, 1e-8, 1.0))

    if tau_params is None:
        time_score = np.zeros_like(dir_score)
    else:
        time_score = _safe_weibull_nll(tau=tau, tau_params=tau_params.astype(np.float64))
    return dir_score, time_score, dir_score + time_score


def _threshold_by_fpr(values: np.ndarray, y_true: np.ndarray, beta: float) -> float:
    neg = values[y_true == 0]
    if neg.size == 0:
        return float("nan")
    return float(np.percentile(neg, 100.0 * (1.0 - beta)))


def _best_f1_threshold(values: np.ndarray, y_true: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y_true, values)
    if t.size == 0:
        return 0.5
    f1 = (2.0 * p[1:] * r[1:]) / np.clip(p[1:] + r[1:], 1e-12, None)
    idx = int(np.nanargmax(f1))
    return float(t[idx])


def _eval_binary(values: np.ndarray, y_true: np.ndarray, threshold: float) -> BinaryEval:
    y = y_true.astype(np.int64)
    y_hat = (values >= float(threshold)).astype(np.int64)

    tp = int(np.sum((y_hat == 1) & (y == 1)))
    fp = int(np.sum((y_hat == 1) & (y == 0)))
    tn = int(np.sum((y_hat == 0) & (y == 0)))
    fn = int(np.sum((y_hat == 0) & (y == 1)))

    n = max(1, tp + fp + tn + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = f1_score(y, y_hat, zero_division=0)
    acc = (tp + tn) / n
    fpr = fp / max(1, fp + tn)
    tpr = rec
    return BinaryEval(
        threshold=float(threshold),
        accuracy=float(acc),
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        fpr=float(fpr),
        tpr=float(tpr),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def _calibrate_platt(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=500,
        class_weight="balanced",
        random_state=20260222,
    )
    clf.fit(score.reshape(-1, 1), y)
    return clf.predict_proba(score.reshape(-1, 1))[:, 1]


def _calibrate_isotonic(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(score, y)
    return iso.transform(score)


def _safe_auc(y: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    if np.unique(y).size < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, v)), float(average_precision_score(y, v))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leakage diagnostic: calibrate on test and evaluate on the same test split."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38",
        help="Dataset root containing train/val/test_negative.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/data/Code/cooling/results/nfa_npz_retrain_h10_logits_prior/best_model.pt",
        help="Current NFA checkpoint path.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test_negative",
        choices=["val", "test_negative"],
        help="Which split to evaluate/calibrate on (for leakage diagnostic).",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.05, help="Target FPR for threshold@beta.")
    parser.add_argument(
        "--calibrators",
        type=str,
        default="platt,isotonic",
        help="Comma list from {platt,isotonic}.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/data/Code/cooling/new_repo_opt/results/leakage_test_calibration",
        help="Output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    calibrators = [s.strip().lower() for s in args.calibrators.split(",") if s.strip()]
    valid_set = {"platt", "isotonic"}
    for c in calibrators:
        if c not in valid_set:
            raise ValueError(f"Unknown calibrator={c}. Use subset of {sorted(valid_set)}")

    import torch

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    k_h = int(ckpt_args.get("k_h", 10))
    history_len = int(ckpt_args.get("history_len", k_h))
    state_emb_dim = int(ckpt_args.get("state_emb_dim", 8))
    ode_scheme = str(ckpt_args.get("ode_scheme", "euler"))

    bundle = load_dc_loose_bundle(args.dataset_root, use_sensor_2_to_9=True)
    dataset = bundle.test_negative if args.split == "test_negative" else bundle.val

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda unavailable, fallback to cpu")
        device = "cpu"

    model = NFAODESequenceWrapper(
        num_states=len(bundle.state_map),
        input_dim=bundle.feature_dim,
        history_len=history_len,
        k_h=k_h,
        state_emb_dim=state_emb_dim,
        ode_scheme=ode_scheme,
        device=device,
    )
    model.load_pretrained_checkpoint(args.checkpoint, local_state_map=bundle.state_map)

    print(f"[run] predict on split={args.split}, n={len(dataset)} ...")
    pred = model.predict_dataset(
        dataset,
        batch_size=args.batch_size,
        log_prefix=f"NFA/{args.split}",
        log_every_batches=20,
        verbose=True,
    )
    y = pred["is_negative"].astype(np.int64)
    cls, cnt = np.unique(y, return_counts=True)
    class_counts = {int(k): int(v) for k, v in zip(cls, cnt)}

    dir_score, time_score, score = _compute_scores(pred)
    score_auc, score_auprc = _safe_auc(y, score)

    rows: List[Dict] = []

    thr_beta_raw = _threshold_by_fpr(score, y, beta=args.beta)
    if np.isfinite(thr_beta_raw):
        m = _eval_binary(score, y, thr_beta_raw)
        rows.append(
            {
                "method": "raw_score",
                "threshold_mode": f"fpr@{args.beta}",
                **asdict(m),
                "roc_auc": score_auc,
                "auprc": score_auprc,
                "brier": float("nan"),
                "logloss": float("nan"),
                "mean_dir_score": float(np.mean(dir_score)),
                "mean_time_score": float(np.mean(time_score)),
            }
        )

    thr_f1_raw = _best_f1_threshold(score, y)
    m = _eval_binary(score, y, thr_f1_raw)
    rows.append(
        {
            "method": "raw_score",
            "threshold_mode": "oracle_best_f1_on_same_test",
            **asdict(m),
            "roc_auc": score_auc,
            "auprc": score_auprc,
            "brier": float("nan"),
            "logloss": float("nan"),
            "mean_dir_score": float(np.mean(dir_score)),
            "mean_time_score": float(np.mean(time_score)),
        }
    )

    if np.unique(y).size < 2:
        print("[warn] single-class labels on this split; supervised calibration skipped.")
    else:
        calibrated: Dict[str, np.ndarray] = {}
        if "platt" in calibrators:
            calibrated["platt"] = _calibrate_platt(score, y)
        if "isotonic" in calibrators:
            calibrated["isotonic"] = _calibrate_isotonic(score, y)

        for name, prob in calibrated.items():
            roc_auc, auprc = _safe_auc(y, prob)
            brier = float(brier_score_loss(y, prob))
            ll = float(log_loss(y, np.clip(prob, 1e-8, 1 - 1e-8)))

            for mode, thr in (
                ("fixed_0.5", 0.5),
                (f"fpr@{args.beta}", _threshold_by_fpr(prob, y, args.beta)),
                ("oracle_best_f1_on_same_test", _best_f1_threshold(prob, y)),
            ):
                if not np.isfinite(thr):
                    continue
                m = _eval_binary(prob, y, thr)
                rows.append(
                    {
                        "method": f"{name}_calibrated_prob",
                        "threshold_mode": mode,
                        **asdict(m),
                        "roc_auc": roc_auc,
                        "auprc": auprc,
                        "brier": brier,
                        "logloss": ll,
                        "mean_dir_score": float(np.mean(dir_score)),
                        "mean_time_score": float(np.mean(time_score)),
                    }
                )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, f"leakage_eval_{args.split}.csv")
    df.to_csv(out_csv, index=False)

    summary = {
        "dataset_root": args.dataset_root,
        "split": args.split,
        "n_samples": int(len(y)),
        "class_counts": class_counts,
        "checkpoint": args.checkpoint,
        "k_h": k_h,
        "history_len": history_len,
        "state_emb_dim": state_emb_dim,
        "ode_scheme": ode_scheme,
        "device": device,
        "beta": float(args.beta),
        "calibrators": calibrators,
        "output_csv": out_csv,
    }
    out_json = os.path.join(args.out_dir, f"leakage_eval_{args.split}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n[done] leakage diagnostic complete")
    print(f"[done] class_counts={class_counts}")
    print(f"[done] csv={out_csv}")
    print(f"[done] json={out_json}")
    if len(df) > 0:
        show_cols = [
            "method",
            "threshold_mode",
            "threshold",
            "f1",
            "recall",
            "precision",
            "fpr",
            "roc_auc",
            "auprc",
            "brier",
            "logloss",
        ]
        show_cols = [c for c in show_cols if c in df.columns]
        print("\n[top rows]")
        print(df[show_cols].sort_values(by=["f1", "auprc"], ascending=False).head(12).to_string(index=False))

    print(
        "\n[warning] This script is intentionally data-leaking "
        "(fit calibration and threshold on the same evaluation split). "
        "Use only for upper-bound diagnostics."
    )


if __name__ == "__main__":
    main()
