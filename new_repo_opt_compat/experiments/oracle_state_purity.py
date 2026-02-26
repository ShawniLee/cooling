#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Oracle audit: NFA internal-state purity vs Naive ODE baseline."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import silhouette_score

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.loader import TransitionSegmentDataset, load_dc_loose_bundle
from models.baselines import NaiveODEBaseline
from models.nfa_ode_seq_wrapper import NFAODESequenceWrapper


@dataclass
class SilhouetteResult:
    score: float
    n_samples: int
    n_classes: int
    dropped_small_class_samples: int
    shuffled_mean: float
    shuffled_std: float


@dataclass
class LeadRecord:
    event_idx: int
    event_len: int
    is_negative: int
    p_next_lead: float
    p_next_last: float
    entropy_lead: float
    entropy_last: float
    entropy_spike: float
    entropy_last_minus_lead: float
    lead_index: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NFA-vs-NaiveODE oracle diagnostic for state-latent alignment and lead-time entropy."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "test_negative"],
        default="test_negative",
        help="Dataset split used for analysis.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=os.path.join(ROOT_DIR, "results", "oracle_state_purity"),
    )
    parser.add_argument(
        "--nfa-checkpoint",
        type=str,
        default="/data/Code/cooling/results/nfa_npz_retrain_h10_logits_prior/best_model.pt",
    )
    parser.add_argument(
        "--b3-checkpoint",
        type=str,
        default=os.path.join(ROOT_DIR, "results", "baseline_ckpts", "b3_naiveode.pt"),
    )
    parser.add_argument(
        "--nfa-history-len",
        type=int,
        default=-1,
        help="Override NFA history length. <=0 uses checkpoint args.history_len.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=0,
        help="Max number of events to analyze. <=0 means all.",
    )
    parser.add_argument(
        "--max-latent-samples",
        type=int,
        default=6000,
        help="Max latent vectors used for silhouette score.",
    )
    parser.add_argument(
        "--lead-steps",
        type=int,
        default=20,
        help="Use t = -(lead_steps) before final transition step.",
    )
    parser.add_argument(
        "--entropy-window",
        type=int,
        default=20,
        help="Window size before transition used to define entropy spike.",
    )
    parser.add_argument(
        "--shuffle-repeats",
        type=int,
        default=8,
        help="Number of shuffled-label runs for randomness control.",
    )
    parser.add_argument(
        "--min-class-samples",
        type=int,
        default=4,
        help="Drop classes with fewer samples than this before silhouette.",
    )
    parser.add_argument(
        "--rare-quantile",
        type=float,
        default=0.10,
        help="Fallback rare-transition quantile on pair-frequency when no is_negative events are selected.",
    )
    parser.add_argument("--seed", type=int, default=20260225)
    return parser.parse_args()


def _select_dataset(bundle, split: str) -> TransitionSegmentDataset:
    if split == "train":
        return bundle.train
    if split == "val":
        return bundle.val
    return bundle.test_negative


def _safe_entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    p = p / np.clip(p.sum(axis=-1, keepdims=True), eps, None)
    return -np.sum(p * np.log(p), axis=-1)


def _silhouette_with_controls(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    min_class_samples: int,
    shuffle_repeats: int,
    rng: np.random.Generator,
) -> SilhouetteResult:
    finite_mask = np.isfinite(X).all(axis=1)
    X = X[finite_mask]
    y = y[finite_mask]

    if X.shape[0] == 0:
        return SilhouetteResult(float("nan"), 0, 0, 0, float("nan"), float("nan"))

    cls_vals, cls_cnt = np.unique(y, return_counts=True)
    keep_cls = cls_vals[cls_cnt >= int(min_class_samples)]
    keep_mask = np.isin(y, keep_cls)
    dropped = int(np.sum(~keep_mask))
    X = X[keep_mask]
    y = y[keep_mask]

    if X.shape[0] <= 2 or np.unique(y).size <= 1:
        return SilhouetteResult(float("nan"), int(X.shape[0]), int(np.unique(y).size), dropped, float("nan"), float("nan"))

    if int(max_samples) > 0 and X.shape[0] > int(max_samples):
        idx = rng.choice(X.shape[0], size=int(max_samples), replace=False)
        X = X[idx]
        y = y[idx]

    # Per-model standardization avoids scale-driven silhouette bias.
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    Xn = (X - mu) / np.clip(sd, 1e-8, None)

    main_score = float(silhouette_score(Xn, y))

    shuffled = []
    for _ in range(max(1, int(shuffle_repeats))):
        y_shuf = y.copy()
        rng.shuffle(y_shuf)
        if np.unique(y_shuf).size <= 1:
            continue
        try:
            shuffled.append(float(silhouette_score(Xn, y_shuf)))
        except Exception:
            continue
    if shuffled:
        shuf_mean = float(np.mean(shuffled))
        shuf_std = float(np.std(shuffled))
    else:
        shuf_mean = float("nan")
        shuf_std = float("nan")

    return SilhouetteResult(
        score=main_score,
        n_samples=int(X.shape[0]),
        n_classes=int(np.unique(y).size),
        dropped_small_class_samples=dropped,
        shuffled_mean=shuf_mean,
        shuffled_std=shuf_std,
    )


def _extract_nfa_for_event(model: NFAODESequenceWrapper, dataset: TransitionSegmentDataset, idx: int) -> Dict[str, np.ndarray]:
    ctx = dataset.get_event_context(idx, history_len=model.history_len)
    s_curr_local = int(ctx["s_curr"])
    s_next_local = int(ctx["s_next"])
    s_curr_model = model._map_local_to_model(s_curr_local)
    s_next_model = model._map_local_to_model(s_next_local)

    pre_x_np = np.asarray(ctx["pre_x"], dtype=np.float32)
    pre_y_np = np.asarray(ctx["pre_y"], dtype=np.float32)
    pre_dt_np = np.asarray(ctx["pre_dt"], dtype=np.float32)
    pre_states_np = np.asarray(ctx["pre_states"], dtype=np.int64)

    fut_x_np = np.asarray(ctx["fut_x"], dtype=np.float32)
    fut_dt_np = np.asarray(ctx["fut_dt"], dtype=np.float32)
    fut_len = int(fut_x_np.shape[0])
    if fut_len <= 0:
        raise RuntimeError(f"Event {idx} has empty future segment.")

    with torch.no_grad():
        if pre_x_np.shape[0] > 0:
            pre_x = torch.tensor(pre_x_np, dtype=torch.float32, device=model.device).unsqueeze(0)
            pre_y = torch.tensor(pre_y_np, dtype=torch.float32, device=model.device).unsqueeze(0)
            pre_dt = torch.tensor(pre_dt_np, dtype=torch.float32, device=model.device).unsqueeze(0).unsqueeze(-1)
            pre_states_local = torch.tensor(pre_states_np, dtype=torch.long, device=model.device)
            if model.local_to_model_idx is None:
                pre_states_model = pre_states_local
            else:
                pre_states_model = model.local_to_model_idx[pre_states_local]
            pre_states_model = pre_states_model.unsqueeze(0).unsqueeze(-1)
            posterior = model.model.forward_posterior(
                in_x=pre_x,
                inputs=torch.cat([pre_x, pre_y], dim=-1),
                aj_states=pre_states_model,
                dt=pre_dt,
            )
            state0 = posterior["states"][:, -1].detach()
        else:
            state0 = torch.zeros(1, model.model.k_h + model.model.k_out + 2, device=model.device)
            state0[:, -1] = float(s_curr_model)

        fut_x = torch.tensor(fut_x_np, dtype=torch.float32, device=model.device).unsqueeze(0)
        fut_dt = torch.tensor(fut_dt_np, dtype=torch.float32, device=model.device).unsqueeze(0).unsqueeze(-1)
        aj_states = torch.full((1, fut_len, 1), fill_value=s_curr_model, dtype=torch.long, device=model.device)
        aj_states[:, -1, 0] = s_next_model

        pred = model.model.forward_prediction(inputs=fut_x, state0=state0, aj_states=aj_states, dt=fut_dt)
        state_all = pred["states"][0]
        z_all = state_all[:, : model.model.k_h].detach().cpu().numpy().astype(np.float32)

        # Evaluate transition distribution from latent at every step.
        z_for_head = state_all[:, : model.model.k_h + model.model.k_out]
        s_head = torch.full((fut_len, 1), fill_value=s_curr_model, dtype=torch.long, device=model.device)
        _, p_all, _ = model.model.aj_odes_forward.prob_heads(z_for_head, s_head)
        p_all_np = p_all.detach().cpu().numpy().astype(np.float32)
        p_to_next = p_all_np[:, int(s_next_model)].astype(np.float32)
        ent = _safe_entropy(p_all_np).astype(np.float32)

    labels_local = np.full((fut_len,), s_curr_local, dtype=np.int64)
    labels_local[-1] = s_next_local

    return {
        "latent": z_all,
        "labels": labels_local,
        "p_to_next": p_to_next,
        "entropy": ent,
        "is_negative": np.array([int(ctx["is_negative"])], dtype=np.int64),
    }


def _extract_b3_for_event(model: NaiveODEBaseline, dataset: TransitionSegmentDataset, idx: int) -> Dict[str, np.ndarray]:
    e = dataset.events[idx]
    x_np = np.asarray(e["x"], dtype=np.float32)
    dt_np = np.asarray(e["dt"], dtype=np.float32)
    s_curr = int(e["s_curr"])
    s_next = int(e["s_next"])
    seq_len = int(x_np.shape[0])
    if seq_len <= 0:
        raise RuntimeError(f"Event {idx} has empty segment.")

    x = torch.tensor(x_np, dtype=torch.float32, device=model.device).unsqueeze(0)
    dt = torch.tensor(dt_np, dtype=torch.float32, device=model.device).unsqueeze(0)
    s_curr_t = torch.tensor([s_curr], dtype=torch.long, device=model.device)

    h = torch.zeros(1, model.hidden_dim, device=model.device)
    emb = model.model.state_emb(s_curr_t)

    h_list = []
    p_list = []
    with torch.no_grad():
        for t in range(seq_len):
            xt = x[:, t, :]
            dt_t = dt[:, t].clamp_min(1e-5).unsqueeze(-1)
            dh = model.model.f_theta(torch.cat([h, xt], dim=-1))
            h = h + dt_t * dh

            logits = model.model.trans_head(torch.cat([h, emb], dim=-1))
            p = torch.softmax(logits, dim=-1)

            h_list.append(h[0].detach().cpu().numpy().astype(np.float32))
            p_list.append(p[0].detach().cpu().numpy().astype(np.float32))

    h_all = np.stack(h_list, axis=0)
    p_all = np.stack(p_list, axis=0)
    p_to_next = p_all[:, s_next].astype(np.float32)
    ent = _safe_entropy(p_all).astype(np.float32)

    labels = np.full((seq_len,), s_curr, dtype=np.int64)
    labels[-1] = s_next
    return {
        "latent": h_all,
        "labels": labels,
        "p_to_next": p_to_next,
        "entropy": ent,
        "is_negative": np.array([int(e["is_negative"])], dtype=np.int64),
    }


def _summarize_lead_records(records: List[LeadRecord]) -> Dict[str, float]:
    if not records:
        return {
            "event_count": 0,
            "mean_p_next_lead": float("nan"),
            "mean_p_next_last": float("nan"),
            "mean_entropy_lead": float("nan"),
            "mean_entropy_last": float("nan"),
            "mean_entropy_spike": float("nan"),
            "mean_entropy_last_minus_lead": float("nan"),
            "median_event_len": float("nan"),
        }

    arr = {
        "p_next_lead": np.array([r.p_next_lead for r in records], dtype=np.float64),
        "p_next_last": np.array([r.p_next_last for r in records], dtype=np.float64),
        "entropy_lead": np.array([r.entropy_lead for r in records], dtype=np.float64),
        "entropy_last": np.array([r.entropy_last for r in records], dtype=np.float64),
        "entropy_spike": np.array([r.entropy_spike for r in records], dtype=np.float64),
        "entropy_last_minus_lead": np.array([r.entropy_last_minus_lead for r in records], dtype=np.float64),
        "event_len": np.array([r.event_len for r in records], dtype=np.float64),
    }
    return {
        "event_count": int(len(records)),
        "mean_p_next_lead": float(np.mean(arr["p_next_lead"])),
        "mean_p_next_last": float(np.mean(arr["p_next_last"])),
        "mean_entropy_lead": float(np.mean(arr["entropy_lead"])),
        "mean_entropy_last": float(np.mean(arr["entropy_last"])),
        "mean_entropy_spike": float(np.mean(arr["entropy_spike"])),
        "mean_entropy_last_minus_lead": float(np.mean(arr["entropy_last_minus_lead"])),
        "median_event_len": float(np.median(arr["event_len"])),
    }


def _build_diagnostic_text(
    nfa_sil: SilhouetteResult,
    b3_sil: SilhouetteResult,
    nfa_lead: Dict[str, float],
    b3_lead: Dict[str, float],
) -> Tuple[str, str]:
    sil_gap = float(nfa_sil.score - b3_sil.score)
    nfa_delta_rand = float(nfa_sil.score - nfa_sil.shuffled_mean)
    b3_delta_rand = float(b3_sil.score - b3_sil.shuffled_mean)
    lead_gap = float(nfa_lead["mean_p_next_lead"] - b3_lead["mean_p_next_lead"])
    entropy_spike_gap = float(nfa_lead["mean_entropy_spike"] - b3_lead["mean_entropy_spike"])

    checks = []
    if np.isfinite(sil_gap):
        checks.append(bool(sil_gap > 0))
    if np.isfinite(nfa_delta_rand) and np.isfinite(b3_delta_rand):
        checks.append(bool(nfa_delta_rand > b3_delta_rand))
    if np.isfinite(lead_gap):
        checks.append(bool(lead_gap > 0))
    if np.isfinite(entropy_spike_gap):
        checks.append(bool(entropy_spike_gap > 0))

    votes = int(sum(1 for x in checks if x))
    total = int(len(checks))
    ratio = float(votes / total) if total > 0 else 0.0

    if ratio >= 0.75 and total >= 2:
        verdict = "NFA shows stronger discrete-logic structure than the Naive ODE baseline."
    elif ratio >= 0.5 and total >= 2:
        verdict = "Evidence is mixed but leans toward NFA learning structured discrete logic."
    else:
        verdict = "Current evidence is insufficient to claim NFA is better than a noisy ODE baseline."

    line = (
        f"Diagnostic verdict: {verdict} "
        f"(votes={votes}/{total}, sil_gap={sil_gap:.4f}, nfa_vs_rand={nfa_delta_rand:.4f}, "
        f"b3_vs_rand={b3_delta_rand:.4f}, lead20_gap={lead_gap:.4f}, "
        f"entropy_spike_gap={entropy_spike_gap:.4f})."
    )
    return verdict, line


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    os.makedirs(args.results_dir, exist_ok=True)
    if not os.path.exists(args.nfa_checkpoint):
        raise FileNotFoundError(f"NFA checkpoint not found: {args.nfa_checkpoint}")
    if not os.path.exists(args.b3_checkpoint):
        raise FileNotFoundError(f"B3 checkpoint not found: {args.b3_checkpoint}")

    print("[oracle] loading dataset...")
    bundle = load_dc_loose_bundle(args.dataset_root, use_sensor_2_to_9=True)
    dataset = _select_dataset(bundle, args.split)

    n_events = len(dataset)
    if int(args.max_events) > 0:
        n_events = min(n_events, int(args.max_events))
    event_indices = list(range(n_events))
    print(f"[oracle] split={args.split}, events={n_events}/{len(dataset)}")

    rare_indices = [i for i in event_indices if int(dataset.events[i]["is_negative"]) == 1]
    rare_source = "is_negative"
    if len(rare_indices) == 0:
        pair_keys = [(int(dataset.events[i]["s_curr"]), int(dataset.events[i]["s_next"])) for i in event_indices]
        uniq, cnt = np.unique(np.asarray(pair_keys, dtype=np.int64), axis=0, return_counts=True)
        pair_to_cnt = {(int(k[0]), int(k[1])): int(v) for k, v in zip(uniq, cnt)}
        per_event_cnt = np.asarray([pair_to_cnt[(int(k[0]), int(k[1]))] for k in pair_keys], dtype=np.int64)
        q = float(np.quantile(per_event_cnt.astype(np.float64), np.clip(float(args.rare_quantile), 0.0, 1.0)))
        thresh = max(1, int(np.floor(q)))
        rare_indices = [i for i, c in zip(event_indices, per_event_cnt.tolist()) if int(c) <= thresh]
        rare_source = f"pair_frequency_q{args.rare_quantile:.2f}_le_{thresh}"
    rare_index_set = set(rare_indices)
    print(f"[oracle] rare-transition source={rare_source}, rare_events={len(rare_indices)}")

    nfa_ckpt_meta = torch.load(args.nfa_checkpoint, map_location="cpu")
    nfa_ckpt_args = nfa_ckpt_meta.get("args", {}) if isinstance(nfa_ckpt_meta, dict) else {}
    nfa_k_h = int(nfa_ckpt_args.get("k_h", 10))
    nfa_history_len = int(
        args.nfa_history_len if int(args.nfa_history_len) > 0 else nfa_ckpt_args.get("history_len", nfa_k_h)
    )
    nfa_state_emb_dim = int(nfa_ckpt_args.get("state_emb_dim", 8))
    nfa_ode_scheme = str(nfa_ckpt_args.get("ode_scheme", "euler"))

    nfa_device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    b3_device = nfa_device

    print("[oracle] loading NFA and NaiveODE checkpoints...")
    nfa = NFAODESequenceWrapper(
        num_states=len(bundle.state_map),
        input_dim=bundle.feature_dim,
        history_len=nfa_history_len,
        k_h=nfa_k_h,
        state_emb_dim=nfa_state_emb_dim,
        ode_scheme=nfa_ode_scheme,
        device=nfa_device,
    )
    nfa.load_pretrained_checkpoint(args.nfa_checkpoint, local_state_map=bundle.state_map)

    b3 = NaiveODEBaseline(
        input_dim=bundle.feature_dim,
        num_states=len(bundle.state_map),
        hidden_dim=64,
        device=b3_device,
    )
    b3.load_checkpoint(args.b3_checkpoint)

    print("[oracle] extracting per-step latents and lead-time traces...")
    nfa_lat, nfa_lab = [], []
    b3_lat, b3_lab = [], []
    nfa_lead_records: List[LeadRecord] = []
    b3_lead_records: List[LeadRecord] = []

    for c, idx in enumerate(event_indices, start=1):
        nfa_out = _extract_nfa_for_event(nfa, dataset, idx)
        b3_out = _extract_b3_for_event(b3, dataset, idx)

        nfa_lat.append(nfa_out["latent"])
        nfa_lab.append(nfa_out["labels"])
        b3_lat.append(b3_out["latent"])
        b3_lab.append(b3_out["labels"])

        if idx in rare_index_set:
            for out, recs in ((nfa_out, nfa_lead_records), (b3_out, b3_lead_records)):
                L = int(out["p_to_next"].shape[0])
                lead_idx = max(0, L - int(args.lead_steps) - 1)
                win_start = max(0, L - int(args.entropy_window))
                ent = out["entropy"]
                recs.append(
                    LeadRecord(
                        event_idx=idx,
                        event_len=L,
                        is_negative=int(dataset.events[idx]["is_negative"]),
                        p_next_lead=float(out["p_to_next"][lead_idx]),
                        p_next_last=float(out["p_to_next"][-1]),
                        entropy_lead=float(ent[lead_idx]),
                        entropy_last=float(ent[-1]),
                        entropy_spike=float(np.max(ent[win_start:]) - ent[win_start]),
                        entropy_last_minus_lead=float(ent[-1] - ent[lead_idx]),
                        lead_index=lead_idx,
                    )
                )

        if c == 1 or c == len(event_indices) or c % 200 == 0:
            print(f"[oracle] progress: {c}/{len(event_indices)} events")

    X_nfa = np.concatenate(nfa_lat, axis=0)
    y_nfa = np.concatenate(nfa_lab, axis=0)
    X_b3 = np.concatenate(b3_lat, axis=0)
    y_b3 = np.concatenate(b3_lab, axis=0)

    print("[oracle] computing silhouette scores...")
    nfa_sil = _silhouette_with_controls(
        X=X_nfa,
        y=y_nfa,
        max_samples=int(args.max_latent_samples),
        min_class_samples=int(args.min_class_samples),
        shuffle_repeats=int(args.shuffle_repeats),
        rng=rng,
    )
    b3_sil = _silhouette_with_controls(
        X=X_b3,
        y=y_b3,
        max_samples=int(args.max_latent_samples),
        min_class_samples=int(args.min_class_samples),
        shuffle_repeats=int(args.shuffle_repeats),
        rng=rng,
    )

    nfa_lead_summary = _summarize_lead_records(nfa_lead_records)
    b3_lead_summary = _summarize_lead_records(b3_lead_records)
    verdict, diagnostic_line = _build_diagnostic_text(nfa_sil, b3_sil, nfa_lead_summary, b3_lead_summary)

    summary = {
        "split": args.split,
        "events_analyzed": int(len(event_indices)),
        "latent_points_nfa": int(X_nfa.shape[0]),
        "latent_points_b3": int(X_b3.shape[0]),
        "rare_events": int(len(nfa_lead_records)),
        "rare_source": rare_source,
        "lead_steps": int(args.lead_steps),
        "entropy_window": int(args.entropy_window),
        "nfa_silhouette": float(nfa_sil.score),
        "b3_silhouette": float(b3_sil.score),
        "silhouette_gap_nfa_minus_b3": float(nfa_sil.score - b3_sil.score),
        "nfa_silhouette_shuffled_mean": float(nfa_sil.shuffled_mean),
        "b3_silhouette_shuffled_mean": float(b3_sil.shuffled_mean),
        "nfa_delta_vs_random": float(nfa_sil.score - nfa_sil.shuffled_mean),
        "b3_delta_vs_random": float(b3_sil.score - b3_sil.shuffled_mean),
        "nfa_lead": nfa_lead_summary,
        "b3_lead": b3_lead_summary,
        "verdict": verdict,
        "diagnostic_line": diagnostic_line,
    }

    summary_df = pd.DataFrame(
        [
            {
                "split": summary["split"],
                "events_analyzed": summary["events_analyzed"],
                "latent_points_nfa": summary["latent_points_nfa"],
                "latent_points_b3": summary["latent_points_b3"],
                "rare_events": summary["rare_events"],
                "rare_source": summary["rare_source"],
                "lead_steps": summary["lead_steps"],
                "nfa_silhouette": summary["nfa_silhouette"],
                "b3_silhouette": summary["b3_silhouette"],
                "silhouette_gap_nfa_minus_b3": summary["silhouette_gap_nfa_minus_b3"],
                "nfa_delta_vs_random": summary["nfa_delta_vs_random"],
                "b3_delta_vs_random": summary["b3_delta_vs_random"],
                "nfa_p_next_lead20": summary["nfa_lead"]["mean_p_next_lead"],
                "b3_p_next_lead20": summary["b3_lead"]["mean_p_next_lead"],
                "nfa_entropy_lead20": summary["nfa_lead"]["mean_entropy_lead"],
                "b3_entropy_lead20": summary["b3_lead"]["mean_entropy_lead"],
                "nfa_entropy_spike": summary["nfa_lead"]["mean_entropy_spike"],
                "b3_entropy_spike": summary["b3_lead"]["mean_entropy_spike"],
                "diagnostic_line": summary["diagnostic_line"],
            }
        ]
    )

    detail = {
        "args": vars(args),
        "summary": summary,
        "nfa_silhouette_detail": nfa_sil.__dict__,
        "b3_silhouette_detail": b3_sil.__dict__,
        "nfa_lead_records": [r.__dict__ for r in nfa_lead_records],
        "b3_lead_records": [r.__dict__ for r in b3_lead_records],
    }

    csv_path = os.path.join(args.results_dir, "oracle_state_purity_summary.csv")
    json_path = os.path.join(args.results_dir, "oracle_state_purity_detailed.json")
    md_path = os.path.join(args.results_dir, "oracle_state_purity_report.md")
    summary_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=2)

    report_lines = [
        "# NFA Internal State Purity vs. Baseline Randomness",
        "",
        f"- Split: `{args.split}`",
        f"- Events analyzed: `{len(event_indices)}`",
        f"- Rare transitions analyzed: `{len(nfa_lead_records)}`",
        f"- Rare-transition source: `{rare_source}`",
        f"- Lead-time definition: `t = -(lead_steps)` with `lead_steps={args.lead_steps}`",
        "",
        "## State-Latent Silhouette",
        "",
        f"- NFA silhouette: `{nfa_sil.score:.6f}`",
        f"- B3 (Naive ODE) silhouette: `{b3_sil.score:.6f}`",
        f"- Gap (NFA - B3): `{(nfa_sil.score - b3_sil.score):.6f}`",
        f"- NFA shuffled-label control: `{nfa_sil.shuffled_mean:.6f} ± {nfa_sil.shuffled_std:.6f}`",
        f"- B3 shuffled-label control: `{b3_sil.shuffled_mean:.6f} ± {b3_sil.shuffled_std:.6f}`",
        "",
        "## Rare-Transition Lead-Time (t-20 by default)",
        "",
        f"- NFA mean P(next|t-20): `{nfa_lead_summary['mean_p_next_lead']:.6f}`",
        f"- B3 mean P(next|t-20): `{b3_lead_summary['mean_p_next_lead']:.6f}`",
        f"- NFA mean entropy spike: `{nfa_lead_summary['mean_entropy_spike']:.6f}`",
        f"- B3 mean entropy spike: `{b3_lead_summary['mean_entropy_spike']:.6f}`",
        "",
        "## Diagnostic",
        "",
        summary["diagnostic_line"],
        "",
        "Question answered: Is the NFA learning discrete logic, or just a noisy ODE?",
        summary["diagnostic_line"],
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print("[oracle] saved:")
    print(f"  - {csv_path}")
    print(f"  - {json_path}")
    print(f"  - {md_path}")
    print(f"[oracle] {diagnostic_line}")


if __name__ == "__main__":
    main()
