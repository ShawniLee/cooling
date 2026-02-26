#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core Experiment C: comprehensive model comparison and ablation."""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
import torch
from scipy.special import gamma, logsumexp
from sklearn.metrics import f1_score


def _safe_weibull_nll_np(tau: np.ndarray, tau_params: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    kappa = np.clip(tau_params[:, 0], eps, None)
    lam = np.clip(tau_params[:, 1], eps, None)
    tau = np.clip(tau, eps, None)
    ratio = np.clip(tau / lam, eps, 1e8)
    log_ratio = np.log(ratio)
    pow_term = np.exp(np.clip(kappa * log_ratio, -60.0, 60.0))
    log_pdf = (
        np.log(kappa)
        - np.log(lam)
        + (kappa - 1.0) * log_ratio
        - pow_term
    )
    return np.clip(-log_pdf, -50.0, 100.0)


def _weibull_expectation(tau_params: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    kappa = np.clip(tau_params[:, 0], eps, None)
    lam = np.clip(tau_params[:, 1], eps, None)
    return lam * gamma(1.0 + 1.0 / kappa)


def _mdn_log1p_expectation_raw_tau(tau_params: np.ndarray) -> np.ndarray:
    """True E[dt] for 2-comp MDN in log1p space: sum_i pi_i*(exp(mu_i+0.5*sigma_i^2)-1)."""
    p = torch.from_numpy(np.asarray(tau_params, dtype=np.float64))
    log_pi = torch.log_softmax(p[:, 0:2], dim=-1)
    mu = p[:, 2:4]
    sigma = torch.clamp(p[:, 4:6], min=1e-6, max=10.0)
    exponent = torch.clamp(mu + 0.5 * sigma.square(), max=10.0)
    comp_exp_dt = torch.exp(exponent) - 1.0
    tau_hat = torch.sum(torch.exp(log_pi) * comp_exp_dt, dim=-1)
    tau_hat = torch.clamp(tau_hat, min=0.0)
    return tau_hat.cpu().numpy()


def _safe_mdn_logsumexp_nll_log1p_np(
    tau: np.ndarray,
    tau_params: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Stable MDN NLL on z=log1p(dt) using logsumexp over two Gaussian components."""
    tau_t = torch.from_numpy(np.clip(np.asarray(tau, dtype=np.float64), eps, None))
    p = torch.from_numpy(np.asarray(tau_params, dtype=np.float64))

    log_pi = torch.log_softmax(p[:, 0:2], dim=-1)
    mu = p[:, 2:4]
    sigma = torch.clamp(p[:, 4:6], min=1e-6, max=10.0)

    z_true = torch.log1p(tau_t).unsqueeze(-1)
    z = (z_true - mu) / sigma
    comp_log_pdf = -torch.log(sigma) - 0.5 * np.log(2.0 * np.pi) - 0.5 * z.square()
    mix_log_pdf = torch.logsumexp(log_pi + comp_log_pdf, dim=-1)
    nll = -mix_log_pdf
    return torch.clamp(nll, min=-50.0, max=100.0).cpu().numpy()


def _length_stability_acc(y_true: np.ndarray, y_pred: np.ndarray, lengths: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    q = np.quantile(lengths, [0.0, 0.25, 0.5, 0.75, 1.0])
    accs = []
    for i in range(4):
        lo = q[i]
        hi = q[i + 1]
        if i < 3:
            mask = (lengths >= lo) & (lengths < hi)
        else:
            mask = (lengths >= lo) & (lengths <= hi)
        if np.any(mask):
            accs.append(float(np.mean(y_pred[mask] == y_true[mask])))
    if len(accs) <= 1:
        return 0.0
    return float(np.std(np.asarray(accs, dtype=np.float64)))


def run_model_comparison(
    models: Dict[str, object],
    eval_dataset,
    output_csv: str,
    batch_size: int = 128,
    log_every_batches: int = 10,
) -> pd.DataFrame:
    """Run Experiment C and save comparison table."""
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    rows = []

    for model_name, model in models.items():
        print(f"[exp_C] evaluating model={model_name}")
        pred = model.predict_dataset(
            eval_dataset,
            batch_size=batch_size,
            log_prefix=f"{model_name}/exp_C",
            log_every_batches=log_every_batches,
            verbose=True,
        )

        p_next = pred["p_next"]
        y_true = pred["s_next"].astype(np.int64)
        y_pred = np.argmax(p_next, axis=-1)
        lengths = pred["lengths"].astype(np.int64)

        top1 = float(np.mean(y_pred == y_true))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        tau_true = pred["tau"].astype(np.float64)
        tau_params = pred["tau_params"]
        if tau_params is None:
            mae = float("nan")
            mape = float("nan")
            nll = float("nan")
        else:
            tau_params = tau_params.astype(np.float64)
            if tau_params.shape[1] == 6 and model_name == "NFA-ODE":
                tau_hat = _mdn_log1p_expectation_raw_tau(tau_params)
                nll = float(np.mean(_safe_mdn_logsumexp_nll_log1p_np(tau=tau_true, tau_params=tau_params)))
            else:
                tau_hat = _weibull_expectation(tau_params)
                nll = float(np.mean(_safe_weibull_nll_np(tau=tau_true, tau_params=tau_params)))
            mae = float(np.mean(np.abs(tau_hat - tau_true)))
            valid = tau_true > 1e-6
            mape = float(np.mean(np.abs((tau_hat[valid] - tau_true[valid]) / tau_true[valid])) * 100.0) if np.any(valid) else float("nan")

        stability_std = _length_stability_acc(y_true=y_true, y_pred=y_pred, lengths=lengths)

        rows.append(
            {
                "model": model_name,
                "top1_acc": top1,
                "macro_f1": macro_f1,
                "tau_mae": mae,
                "tau_mape_percent": mape,
                "tau_nll": nll,
                "len_stability_acc_std": stability_std,
            }
        )
        print(
            f"[exp_C] model={model_name} done: top1={top1:.4f}, "
            f"macro_f1={macro_f1:.4f}, tau_nll={nll:.4f}"
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["top1_acc", "macro_f1"], ascending=False).reset_index(drop=True)
    df.to_csv(output_csv, index=False)

    print(f"[exp_C] saved comparison table: {output_csv}")
    return df
