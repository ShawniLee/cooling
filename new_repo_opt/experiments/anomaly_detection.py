#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optimized Experiment B/D for timing-anomaly sensitivity."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from sklearn.metrics import average_precision_score, roc_auc_score

from data.loader import TransitionSegmentDataset


def _safe_weibull_nll(tau: np.ndarray, tau_params: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    kappa = np.clip(tau_params[:, 0], eps, None)
    lam = np.clip(tau_params[:, 1], eps, None)
    tau = np.clip(tau, eps, None)
    ratio = np.clip(tau / lam, eps, 1e8)
    log_ratio = np.log(ratio)
    pow_term = np.exp(np.clip(kappa * log_ratio, -60.0, 60.0))
    log_pdf = np.log(kappa) - np.log(lam) + (kappa - 1.0) * log_ratio - pow_term
    return np.clip(-log_pdf, -50.0, 100.0)


def _safe_mdn_lognormal_nll(tau: np.ndarray, tau_params: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    log_pi = tau_params[:, 0:2]
    mu = tau_params[:, 2:4]
    sigma = np.clip(tau_params[:, 4:6], 1e-6, 10.0)

    log_pi = log_pi - logsumexp(log_pi, axis=-1, keepdims=True)
    tau_safe = np.clip(tau, eps, None)
    log_tau = np.log(tau_safe)[:, None]
    z = (log_tau - mu) / (sigma + eps)
    comp_log_pdf = -log_tau - np.log(sigma + eps) - 0.5 * np.log(2.0 * np.pi) - 0.5 * np.square(z)
    mix_log_pdf = logsumexp(log_pi + comp_log_pdf, axis=-1)
    return np.clip(-mix_log_pdf, -50.0, 100.0)


def _select_score(
    dir_score: np.ndarray,
    time_score: np.ndarray,
    total_score: np.ndarray,
    score_mode: str,
) -> np.ndarray:
    if score_mode == "dir_only":
        return dir_score
    if score_mode == "time_only":
        return time_score
    if score_mode == "dir_plus_time":
        return total_score
    raise ValueError(f"Unknown score_mode={score_mode}")


def _compute_scores(pred: Dict[str, np.ndarray], tau_override: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_next = pred["p_next"]
    s_next = pred["s_next"].astype(np.int64)
    tau = pred["tau"].astype(np.float64)
    tau_params = pred["tau_params"]

    p_obs = p_next[np.arange(len(s_next)), s_next]
    dir_score = -np.log(np.clip(p_obs, 1e-8, 1.0))

    if tau_params is None:
        time_score = np.zeros_like(dir_score)
    else:
        tau_params = tau_params.astype(np.float64)
        tau_use = tau if tau_override is None else tau_override.astype(np.float64)
        if tau_params.shape[1] == 6:
            time_score = _safe_mdn_lognormal_nll(tau=tau_use, tau_params=tau_params)
        else:
            time_score = _safe_weibull_nll(tau=tau_use, tau_params=tau_params)

    return dir_score, time_score, dir_score + time_score


def _quantile_threshold(scores: np.ndarray, beta: float) -> float:
    if scores.size == 0:
        return float("inf")
    return float(np.percentile(scores, 100.0 * (1.0 - beta)))


def _normalized_auc(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return float("nan")
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    span = x[-1] - x[0]
    if span <= 1e-12:
        return float(np.mean(y))
    return float(np.trapz(y, x) / span)


def _safe_binary_auc(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    if np.unique(labels).size < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores))


def run_score_ablation(
    models: Dict[str, object],
    reference_dataset,
    eval_dataset,
    results_dir: str,
    beta: float = 0.05,
    batch_size: int = 128,
    log_every_batches: int = 20,
) -> pd.DataFrame:
    """Score ablation: compare dir-only / time-only / dir+time on real eval labels."""
    os.makedirs(results_dir, exist_ok=True)

    rows: List[Dict] = []
    score_modes = ("dir_only", "time_only", "dir_plus_time")
    print(
        "[score_ablation] setup: "
        f"beta={beta}, modes={list(score_modes)}, ref_split={reference_dataset.split_name}, eval_split={eval_dataset.split_name}"
    )

    for model_name, model in models.items():
        print(f"[score_ablation] evaluating model={model_name}")
        pred_ref = model.predict_dataset(
            reference_dataset,
            batch_size=batch_size,
            log_prefix=f"{model_name}/score_ablation_ref",
            log_every_batches=log_every_batches,
            verbose=True,
        )
        pred_eval = model.predict_dataset(
            eval_dataset,
            batch_size=batch_size,
            log_prefix=f"{model_name}/score_ablation_eval",
            log_every_batches=log_every_batches,
            verbose=True,
        )

        labels_ref = pred_ref["is_negative"].astype(np.int64)
        labels_eval = pred_eval["is_negative"].astype(np.int64)

        ref_normal_mask = labels_ref == 0
        if not np.any(ref_normal_mask):
            ref_normal_mask = np.ones_like(labels_ref, dtype=bool)

        eval_neg_mask = labels_eval == 0
        eval_pos_mask = labels_eval == 1

        dir_ref, time_ref, total_ref = _compute_scores(pred_ref)
        dir_eval, time_eval, total_eval = _compute_scores(pred_eval)
        score_ref_map = {
            "dir_only": dir_ref.astype(np.float64),
            "time_only": time_ref.astype(np.float64),
            "dir_plus_time": total_ref.astype(np.float64),
        }
        score_eval_map = {
            "dir_only": dir_eval.astype(np.float64),
            "time_only": time_eval.astype(np.float64),
            "dir_plus_time": total_eval.astype(np.float64),
        }

        for mode in score_modes:
            s_ref = score_ref_map[mode]
            s_eval = score_eval_map[mode]

            threshold = _quantile_threshold(s_ref[ref_normal_mask], beta=beta)
            base_rate_ref = float(np.mean(s_ref[ref_normal_mask] >= threshold))
            fpr_eval = float(np.mean(s_eval[eval_neg_mask] >= threshold)) if np.any(eval_neg_mask) else float("nan")
            recall_eval = float(np.mean(s_eval[eval_pos_mask] >= threshold)) if np.any(eval_pos_mask) else float("nan")
            auroc_eval, auprc_eval = _safe_binary_auc(labels_eval, s_eval)

            rows.append(
                {
                    "model": model_name,
                    "score_mode": mode,
                    "beta": beta,
                    "threshold_beta": threshold,
                    "ref_baseline_detection_rate": base_rate_ref,
                    "eval_fpr@threshold_beta": fpr_eval,
                    "eval_recall@threshold_beta": recall_eval,
                    "eval_auroc": auroc_eval,
                    "eval_auprc": auprc_eval,
                    "mean_ref_score": float(np.mean(s_ref)),
                    "mean_eval_score": float(np.mean(s_eval)),
                    "n_ref": int(len(s_ref)),
                    "n_eval": int(len(s_eval)),
                    "n_eval_neg": int(np.sum(eval_neg_mask)),
                    "n_eval_pos": int(np.sum(eval_pos_mask)),
                }
            )

        print(f"[score_ablation] model={model_name} done")

    df = pd.DataFrame(rows)
    if len(df) > 0:
        max_auprc = df.groupby("model")["eval_auprc"].transform("max")
        df["is_best_auprc_within_model"] = (df["eval_auprc"] >= max_auprc - 1e-12).astype(int)
    else:
        df["is_best_auprc_within_model"] = []

    out_csv = os.path.join(results_dir, "exp_score_ablation.csv")
    df.to_csv(out_csv, index=False)

    print("[score_ablation] saved:")
    print(f"  - {out_csv}")
    return df


def run_experiment_b_timing_only(
    models: Dict[str, object],
    reference_dataset,
    results_dir: str,
    beta: float = 0.05,
    early_factors: Sequence[float] = (0.6, 0.75, 0.9),
    late_factors: Sequence[float] = (1.1, 1.25, 1.5),
    batch_size: int = 128,
    log_every_batches: int = 20,
    score_mode: str = "dir_plus_time",
) -> pd.DataFrame:
    """Experiment B (optimized): same transition pair, timing-only anomaly."""
    os.makedirs(results_dir, exist_ok=True)

    early_factors = tuple(sorted(float(v) for v in early_factors if float(v) < 1.0))
    late_factors = tuple(sorted(float(v) for v in late_factors if float(v) > 1.0))

    summary_rows: List[Dict] = []
    detail_rows: List[Dict] = []

    print(
        "[exp_B_opt] timing-only setup: "
        f"beta={beta}, score_mode={score_mode}, "
        f"early_factors={list(early_factors)}, late_factors={list(late_factors)}"
    )

    for model_name, model in models.items():
        print(f"[exp_B_opt] evaluating model={model_name}")
        pred_ref = model.predict_dataset(
            reference_dataset,
            batch_size=batch_size,
            log_prefix=f"{model_name}/exp_B_opt_ref",
            log_every_batches=log_every_batches,
            verbose=True,
        )

        dir_ref, time_ref, total_ref = _compute_scores(pred_ref)
        score_ref = _select_score(dir_score=dir_ref, time_score=time_ref, total_score=total_ref, score_mode=score_mode)
        tau_ref = pred_ref["tau"].astype(np.float64)
        threshold = _quantile_threshold(score_ref, beta=beta)
        base_rate = float(np.mean(score_ref >= threshold))

        early_det, late_det, deltas = [], [], []

        for f in early_factors:
            tau_shift = tau_ref * float(f)
            d_shift, t_shift, total_shift = _compute_scores(pred_ref, tau_override=tau_shift)
            score_shift = _select_score(dir_score=d_shift, time_score=t_shift, total_score=total_shift, score_mode=score_mode)

            labels = np.concatenate([np.zeros_like(score_ref, dtype=np.int64), np.ones_like(score_shift, dtype=np.int64)])
            scores = np.concatenate([score_ref, score_shift])
            auroc_pair = float(roc_auc_score(labels, scores))
            auprc_pair = float(average_precision_score(labels, scores))

            det = float(np.mean(score_shift >= threshold))
            delta = det - base_rate
            early_det.append(det)
            deltas.append(delta)

            detail_rows.append(
                {
                    "model": model_name,
                    "shift_type": "early_factor",
                    "factor": float(f),
                    "detection_rate": det,
                    "delta_vs_baseline": delta,
                    "baseline_detection_rate": base_rate,
                    "threshold_beta": threshold,
                    "pair_auroc": auroc_pair,
                    "pair_auprc": auprc_pair,
                    "beta": beta,
                }
            )

        for f in late_factors:
            tau_shift = tau_ref * float(f)
            d_shift, t_shift, total_shift = _compute_scores(pred_ref, tau_override=tau_shift)
            score_shift = _select_score(dir_score=d_shift, time_score=t_shift, total_score=total_shift, score_mode=score_mode)

            labels = np.concatenate([np.zeros_like(score_ref, dtype=np.int64), np.ones_like(score_shift, dtype=np.int64)])
            scores = np.concatenate([score_ref, score_shift])
            auroc_pair = float(roc_auc_score(labels, scores))
            auprc_pair = float(average_precision_score(labels, scores))

            det = float(np.mean(score_shift >= threshold))
            delta = det - base_rate
            late_det.append(det)
            deltas.append(delta)

            detail_rows.append(
                {
                    "model": model_name,
                    "shift_type": "late_factor",
                    "factor": float(f),
                    "detection_rate": det,
                    "delta_vs_baseline": delta,
                    "baseline_detection_rate": base_rate,
                    "threshold_beta": threshold,
                    "pair_auroc": auroc_pair,
                    "pair_auprc": auprc_pair,
                    "beta": beta,
                }
            )

        x_early = np.array([0.0] + [1.0 - v for v in early_factors], dtype=np.float64)
        y_early = np.array([base_rate] + early_det, dtype=np.float64)
        x_late = np.array([0.0] + [v - 1.0 for v in late_factors], dtype=np.float64)
        y_late = np.array([base_rate] + late_det, dtype=np.float64)

        summary_rows.append(
            {
                "model": model_name,
                "threshold_beta": threshold,
                "baseline_detection_rate": base_rate,
                "timing_only_early_auc": _normalized_auc(x_early, y_early),
                "timing_only_late_auc": _normalized_auc(x_late, y_late),
                "timing_only_sensitivity_index": float(np.mean(deltas)) if deltas else float("nan"),
                "mean_dir_score": float(np.mean(dir_ref)),
                "mean_time_score": float(np.mean(time_ref)),
                "mean_selected_score": float(np.mean(score_ref)),
                "score_mode": score_mode,
                "beta": beta,
            }
        )
        print(
            f"[exp_B_opt] model={model_name} done: "
            f"sens_idx={summary_rows[-1]['timing_only_sensitivity_index']:.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)

    summary_path = os.path.join(results_dir, "exp_B_timing_only_metrics.csv")
    detail_path = os.path.join(results_dir, "exp_B_timing_only_detail.csv")
    fig_path = os.path.join(results_dir, "exp_B_timing_only_sensitivity.png")
    auc_fig_path = os.path.join(results_dir, "exp_B_timing_only_pair_auc.png")

    summary_df.to_csv(summary_path, index=False)
    detail_df.to_csv(detail_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for model_name in summary_df["model"].tolist():
        pe = detail_df[(detail_df["model"] == model_name) & (detail_df["shift_type"] == "early_factor")].sort_values("factor")
        pl = detail_df[(detail_df["model"] == model_name) & (detail_df["shift_type"] == "late_factor")].sort_values("factor")
        if len(pe) > 0:
            axes[0].plot(pe["factor"].values, pe["detection_rate"].values, marker="o", linewidth=2, label=model_name)
        if len(pl) > 0:
            axes[1].plot(pl["factor"].values, pl["detection_rate"].values, marker="o", linewidth=2, label=model_name)

    axes[0].set_title("Experiment B (Timing-only): Early")
    axes[0].set_xlabel("Tau scaling factor (<1)")
    axes[0].set_ylabel(f"Detection Rate @ threshold(beta={beta})")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].set_title("Experiment B (Timing-only): Late")
    axes[1].set_xlabel("Tau scaling factor (>1)")
    axes[1].grid(True, linestyle="--", alpha=0.3)

    h, l = axes[1].get_legend_handles_labels()
    if h:
        axes[1].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    for model_name in summary_df["model"].tolist():
        p = detail_df[detail_df["model"] == model_name]
        if len(p) > 0:
            plt.plot(np.arange(len(p)), p["pair_auprc"].values, marker="o", linewidth=2, label=model_name)
    plt.title("Experiment B (Timing-only): Pair AUPRC across shifts")
    plt.xlabel("Shift index")
    plt.ylabel("Pair AUPRC")
    plt.grid(True, linestyle="--", alpha=0.3)
    h, l = plt.gca().get_legend_handles_labels()
    if h:
        plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(auc_fig_path, dpi=180)
    plt.close()

    # Backward-compatible aliases
    summary_df.to_csv(os.path.join(results_dir, "exp_B_anomaly_metrics.csv"), index=False)

    print("[exp_B_opt] saved:")
    print(f"  - {summary_path}")
    print(f"  - {detail_path}")
    print(f"  - {fig_path}")
    print(f"  - {auc_fig_path}")
    return summary_df


def _event_dt_step(event: Dict) -> float:
    dt = np.asarray(event["dt"], dtype=np.float64)
    pos = dt[dt > 0]
    if pos.size == 0:
        return 1e-2
    return float(np.median(pos))


def _perturb_event_early_abs(event: Dict, offset_abs: float) -> Dict:
    e = dict(event)
    x = np.asarray(e["x"], dtype=np.float32)
    dt = np.asarray(e["dt"], dtype=np.float32)
    tau = float(e["tau"])
    if x.shape[0] <= 1 or tau <= 1e-6:
        e["is_negative"] = 1
        return e

    keep_target = max(1e-6, tau - float(offset_abs))
    cs = np.cumsum(np.clip(dt, 1e-6, None))
    keep_len = int(np.searchsorted(cs, keep_target, side="right"))
    keep_len = max(1, min(keep_len, x.shape[0] - 1))

    x_new = x[:keep_len].copy()
    dt_new = np.clip(dt[:keep_len].copy(), 1e-6, None)

    e["x"] = x_new
    e["dt"] = dt_new
    e["tau"] = float(np.sum(dt_new))
    e["is_negative"] = 1
    return e


def _perturb_event_late_abs(event: Dict, offset_abs: float, noise_scale: float, rng: np.random.Generator) -> Dict:
    e = dict(event)
    x = np.asarray(e["x"], dtype=np.float32)
    dt = np.asarray(e["dt"], dtype=np.float32)
    if x.shape[0] == 0:
        e["is_negative"] = 1
        return e

    dt_step = max(1e-6, _event_dt_step(e))
    n_extra = max(1, int(np.round(float(offset_abs) / dt_step)))
    dt_extra = np.full((n_extra,), float(offset_abs) / float(n_extra), dtype=np.float32)
    dt_extra = np.clip(dt_extra, 1e-6, None)

    last_x = x[-1].astype(np.float32)
    seg_std = np.maximum(np.std(x, axis=0).astype(np.float32), 1e-6)
    noise = rng.normal(0.0, noise_scale, size=(n_extra, x.shape[1])).astype(np.float32) * seg_std.reshape(1, -1)
    x_extra = last_x.reshape(1, -1) + noise

    x_new = np.concatenate([x, x_extra], axis=0).astype(np.float32)
    dt_new = np.concatenate([np.clip(dt, 1e-6, None), dt_extra], axis=0).astype(np.float32)

    e["x"] = x_new
    e["dt"] = dt_new
    e["tau"] = float(np.sum(dt_new))
    e["is_negative"] = 1
    return e


def _build_abs_shift_dataset(
    base_dataset: TransitionSegmentDataset,
    shift_type: str,
    offset_abs: float,
    noise_scale: float = 0.01,
    seed: int = 20260221,
) -> TransitionSegmentDataset:
    rng = np.random.default_rng(seed)
    out_events: List[Dict] = []
    for e in base_dataset.events:
        if shift_type == "early_abs":
            out_events.append(_perturb_event_early_abs(e, offset_abs=offset_abs))
        elif shift_type == "late_abs":
            out_events.append(_perturb_event_late_abs(e, offset_abs=offset_abs, noise_scale=noise_scale, rng=rng))
        else:
            raise ValueError(f"Unknown shift_type={shift_type}")
    return base_dataset.clone_with_events(out_events, split_name=f"{base_dataset.split_name}_{shift_type}")


def run_experiment_d_absolute_offset(
    models: Dict[str, object],
    reference_dataset: TransitionSegmentDataset,
    results_dir: str,
    beta: float = 0.05,
    early_offsets: Optional[Sequence[float]] = None,
    late_offsets: Optional[Sequence[float]] = None,
    adaptive_offset_ratios: Sequence[float] = (0.1, 0.2, 0.4),
    late_noise_scale: float = 0.01,
    batch_size: int = 128,
    log_every_batches: int = 20,
    score_mode: str = "dir_plus_time",
) -> pd.DataFrame:
    """Experiment D: absolute timing shift with adaptive scale."""
    os.makedirs(results_dir, exist_ok=True)

    tau_ref_values = np.array([float(e["tau"]) for e in reference_dataset.events], dtype=np.float64)
    tau_median = float(np.quantile(tau_ref_values, 0.5))

    if early_offsets is None:
        early_offsets = tuple(float(r) * tau_median for r in adaptive_offset_ratios)
    if late_offsets is None:
        late_offsets = tuple(float(r) * tau_median for r in adaptive_offset_ratios)

    early_offsets = tuple(sorted(float(v) for v in early_offsets if float(v) > 0))
    late_offsets = tuple(sorted(float(v) for v in late_offsets if float(v) > 0))

    print(
        "[exp_D_opt] absolute-offset setup: "
        f"beta={beta}, score_mode={score_mode}, tau_median={tau_median:.4f}s, "
        f"early_offsets={list(early_offsets)}, late_offsets={list(late_offsets)}, "
        f"late_noise_scale={late_noise_scale}"
    )

    detail_rows: List[Dict] = []
    summary_rows: List[Dict] = []

    for model_name, model in models.items():
        print(f"[exp_D_opt] evaluating model={model_name}")
        pred_ref = model.predict_dataset(
            reference_dataset,
            batch_size=batch_size,
            log_prefix=f"{model_name}/exp_D_opt_ref",
            log_every_batches=log_every_batches,
            verbose=True,
        )
        d_ref, t_ref, total_ref = _compute_scores(pred_ref)
        score_ref = _select_score(dir_score=d_ref, time_score=t_ref, total_score=total_ref, score_mode=score_mode)
        threshold = _quantile_threshold(score_ref, beta=beta)
        base_rate = float(np.mean(score_ref >= threshold))

        early_det, late_det, deltas = [], [], []

        for off in early_offsets:
            ds_shift = _build_abs_shift_dataset(reference_dataset, "early_abs", offset_abs=float(off), noise_scale=late_noise_scale)
            pred_shift = model.predict_dataset(
                ds_shift,
                batch_size=batch_size,
                log_prefix=f"{model_name}/exp_D_opt_early_{off:.3f}s",
                log_every_batches=log_every_batches,
                verbose=True,
            )
            d_shift, t_shift, total_shift = _compute_scores(pred_shift)
            score_shift = _select_score(dir_score=d_shift, time_score=t_shift, total_score=total_shift, score_mode=score_mode)
            det = float(np.mean(score_shift >= threshold))
            delta = det - base_rate
            early_det.append(det)
            deltas.append(delta)

            labels = np.concatenate([np.zeros_like(score_ref, dtype=np.int64), np.ones_like(score_shift, dtype=np.int64)])
            scores = np.concatenate([score_ref, score_shift])
            auroc_pair = float(roc_auc_score(labels, scores))
            auprc_pair = float(average_precision_score(labels, scores))

            detail_rows.append(
                {
                    "model": model_name,
                    "shift_type": "early_abs",
                    "offset_seconds": float(off),
                    "detection_rate": det,
                    "delta_vs_baseline": delta,
                    "baseline_detection_rate": base_rate,
                    "threshold_beta": threshold,
                    "pair_auroc": auroc_pair,
                    "pair_auprc": auprc_pair,
                    "beta": beta,
                }
            )

        for off in late_offsets:
            ds_shift = _build_abs_shift_dataset(reference_dataset, "late_abs", offset_abs=float(off), noise_scale=late_noise_scale)
            pred_shift = model.predict_dataset(
                ds_shift,
                batch_size=batch_size,
                log_prefix=f"{model_name}/exp_D_opt_late_{off:.3f}s",
                log_every_batches=log_every_batches,
                verbose=True,
            )
            d_shift, t_shift, total_shift = _compute_scores(pred_shift)
            score_shift = _select_score(dir_score=d_shift, time_score=t_shift, total_score=total_shift, score_mode=score_mode)
            det = float(np.mean(score_shift >= threshold))
            delta = det - base_rate
            late_det.append(det)
            deltas.append(delta)

            labels = np.concatenate([np.zeros_like(score_ref, dtype=np.int64), np.ones_like(score_shift, dtype=np.int64)])
            scores = np.concatenate([score_ref, score_shift])
            auroc_pair = float(roc_auc_score(labels, scores))
            auprc_pair = float(average_precision_score(labels, scores))

            detail_rows.append(
                {
                    "model": model_name,
                    "shift_type": "late_abs",
                    "offset_seconds": float(off),
                    "detection_rate": det,
                    "delta_vs_baseline": delta,
                    "baseline_detection_rate": base_rate,
                    "threshold_beta": threshold,
                    "pair_auroc": auroc_pair,
                    "pair_auprc": auprc_pair,
                    "beta": beta,
                }
            )

        xe = np.array([0.0] + list(early_offsets), dtype=np.float64)
        ye = np.array([base_rate] + early_det, dtype=np.float64)
        xl = np.array([0.0] + list(late_offsets), dtype=np.float64)
        yl = np.array([base_rate] + late_det, dtype=np.float64)

        summary_rows.append(
            {
                "model": model_name,
                "baseline_detection_rate": base_rate,
                "threshold_beta": threshold,
                "abs_early_sensitivity_auc": _normalized_auc(xe, ye),
                "abs_late_sensitivity_auc": _normalized_auc(xl, yl),
                "abs_offset_sensitivity_index": float(np.mean(deltas)) if deltas else float("nan"),
                "score_mode": score_mode,
                "beta": beta,
                "tau_median_seconds": tau_median,
            }
        )

        print(
            f"[exp_D_opt] model={model_name} done: "
            f"index={summary_rows[-1]['abs_offset_sensitivity_index']:.4f}"
        )

    detail_df = pd.DataFrame(detail_rows)
    summary_df = pd.DataFrame(summary_rows)

    summary_path = os.path.join(results_dir, "exp_D_absolute_offset_metrics.csv")
    detail_path = os.path.join(results_dir, "exp_D_absolute_offset_detail.csv")
    fig_path = os.path.join(results_dir, "exp_D_absolute_offset_sensitivity.png")
    summary_df.to_csv(summary_path, index=False)
    detail_df.to_csv(detail_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for model_name in summary_df["model"].tolist():
        pe = detail_df[(detail_df["model"] == model_name) & (detail_df["shift_type"] == "early_abs")].sort_values("offset_seconds")
        pl = detail_df[(detail_df["model"] == model_name) & (detail_df["shift_type"] == "late_abs")].sort_values("offset_seconds")
        if len(pe) > 0:
            axes[0].plot(pe["offset_seconds"].values, pe["detection_rate"].values, marker="o", linewidth=2, label=model_name)
        if len(pl) > 0:
            axes[1].plot(pl["offset_seconds"].values, pl["detection_rate"].values, marker="o", linewidth=2, label=model_name)

    axes[0].set_title("Experiment D (Absolute): Early Cut")
    axes[0].set_xlabel("Offset seconds")
    axes[0].set_ylabel(f"Detection Rate @ threshold(beta={beta})")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].set_title("Experiment D (Absolute): Late Hold")
    axes[1].set_xlabel("Offset seconds")
    axes[1].grid(True, linestyle="--", alpha=0.3)

    h, l = axes[1].get_legend_handles_labels()
    if h:
        axes[1].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()

    print("[exp_D_opt] saved:")
    print(f"  - {summary_path}")
    print(f"  - {detail_path}")
    print(f"  - {fig_path}")
    return summary_df


# Compatibility alias for previous interface name.
def run_anomaly_detection(*args, **kwargs):
    return run_experiment_b_timing_only(*args, **kwargs)
