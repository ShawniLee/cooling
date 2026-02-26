#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze per-state duration multimodality and latent split potential."""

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

# Important: import torch before numpy/sklearn here to avoid OpenMP SHM crash in this environment.
import torch
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.loader import TransitionSegmentDataset, load_dc_loose_bundle
from models.nfa_ode_seq_wrapper import NFAODESequenceWrapper


@dataclass
class StateResult:
    state: int
    n_events: int
    bic_1: float
    bic_2: float
    is_multimodal: int
    align_acc: float
    ari: float
    nmi: float
    median_tau_cluster0: float
    median_tau_cluster1: float
    median_ratio: float
    cluster0_n: int
    cluster1_n: int
    separable: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="State-duration multimodality and split-potential analysis.")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38",
    )
    parser.add_argument(
        "--nfa-checkpoint",
        type=str,
        default="/data/Code/cooling/results/nfa_npz_retrain_h10_logits_prior/best_model.pt",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=os.path.join(ROOT_DIR, "results", "state_duration_multimodality"),
    )
    parser.add_argument(
        "--analysis-split",
        type=str,
        choices=["train", "val", "test_negative"],
        default="train",
        help="Split used for state-wise sub-clustering analysis.",
    )
    parser.add_argument(
        "--baseline-train-split",
        type=str,
        choices=["train", "val", "test_negative"],
        default="train",
        help="Split used to fit bins and classifiers for 3-class timing baseline.",
    )
    parser.add_argument(
        "--baseline-test-split",
        type=str,
        choices=["train", "val", "test_negative"],
        default="test_negative",
        help="Split used to evaluate 3-class timing baseline.",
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
        help="Max events for analysis split. <=0 means all.",
    )
    parser.add_argument("--min-events-per-state", type=int, default=25)
    parser.add_argument("--random-seed", type=int, default=20260225)
    parser.add_argument("--state-acc-thresh", type=float, default=0.70)
    parser.add_argument("--state-ari-thresh", type=float, default=0.20)
    parser.add_argument("--state-median-ratio-thresh", type=float, default=1.50)
    parser.add_argument("--log-every", type=int, default=200)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _select_dataset(bundle, split: str) -> TransitionSegmentDataset:
    if split == "train":
        return bundle.train
    if split == "val":
        return bundle.val
    return bundle.test_negative


def _load_nfa(args: argparse.Namespace, num_states: int, input_dim: int, state_map: Dict[int, int]) -> NFAODESequenceWrapper:
    if not os.path.exists(args.nfa_checkpoint):
        raise FileNotFoundError(f"NFA checkpoint not found: {args.nfa_checkpoint}")

    meta = torch.load(args.nfa_checkpoint, map_location="cpu")
    ckpt_args = meta.get("args", {}) if isinstance(meta, dict) else {}
    k_h = int(ckpt_args.get("k_h", 10))
    history_len = int(args.nfa_history_len if int(args.nfa_history_len) > 0 else ckpt_args.get("history_len", k_h))
    state_emb_dim = int(ckpt_args.get("state_emb_dim", 8))
    ode_scheme = str(ckpt_args.get("ode_scheme", "euler"))

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    model = NFAODESequenceWrapper(
        num_states=num_states,
        input_dim=input_dim,
        history_len=history_len,
        k_h=k_h,
        state_emb_dim=state_emb_dim,
        ode_scheme=ode_scheme,
        device=device,
    )
    model.load_pretrained_checkpoint(args.nfa_checkpoint, local_state_map=state_map)
    return model


@torch.no_grad()
def _extract_event_latent_tau(
    model: NFAODESequenceWrapper,
    dataset: TransitionSegmentDataset,
    event_idx: int,
) -> Tuple[np.ndarray, float, int]:
    ctx = dataset.get_event_context(event_idx, history_len=model.history_len)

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
        raise RuntimeError(f"Event {event_idx} has empty future segment.")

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

    pred = model.model.forward_prediction(
        inputs=fut_x,
        state0=state0,
        aj_states=aj_states,
        dt=fut_dt,
    )

    z_last = pred["states"][0, fut_len - 1, : model.model.k_h].detach().cpu().numpy().astype(np.float32)
    tau = float(ctx["tau"])
    return z_last, tau, s_curr_local


def _extract_split_latents(
    model: NFAODESequenceWrapper,
    dataset: TransitionSegmentDataset,
    max_events: int,
    log_every: int,
    prefix: str,
) -> Dict[str, np.ndarray]:
    n_total = len(dataset)
    n_use = n_total if int(max_events) <= 0 else min(n_total, int(max_events))
    idxs = list(range(n_use))

    latents: List[np.ndarray] = []
    tau_vals: List[float] = []
    s_curr_vals: List[int] = []
    for i, idx in enumerate(idxs, start=1):
        z_last, tau, s_curr = _extract_event_latent_tau(model, dataset, idx)
        latents.append(z_last)
        tau_vals.append(float(tau))
        s_curr_vals.append(int(s_curr))
        if i == 1 or i == len(idxs) or (i % max(1, int(log_every)) == 0):
            print(f"[{prefix}] progress: {i}/{len(idxs)}")

    return {
        "latent": np.stack(latents, axis=0).astype(np.float32),
        "tau": np.asarray(tau_vals, dtype=np.float64),
        "s_curr": np.asarray(s_curr_vals, dtype=np.int64),
    }


def _best_binary_acc(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape[0] == 0:
        return float("nan")
    acc0 = float(np.mean(a == b))
    acc1 = float(np.mean(a != b))
    return max(acc0, acc1)


def _safe_median_ratio(v0: np.ndarray, v1: np.ndarray) -> float:
    m0 = float(np.median(v0)) if v0.size > 0 else np.nan
    m1 = float(np.median(v1)) if v1.size > 0 else np.nan
    lo = min(m0, m1)
    hi = max(m0, m1)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0:
        return float("nan")
    return float(hi / lo)


def _state_multimodality_and_alignment(
    Z: np.ndarray,
    tau: np.ndarray,
    s_curr: np.ndarray,
    min_events_per_state: int,
    seed: int,
    acc_thresh: float,
    ari_thresh: float,
    ratio_thresh: float,
) -> List[StateResult]:
    out: List[StateResult] = []
    states = sorted(np.unique(s_curr).tolist())

    for s in states:
        mask = s_curr == int(s)
        n = int(mask.sum())
        if n < int(min_events_per_state):
            continue

        z_s = Z[mask]
        tau_s = np.asarray(tau[mask], dtype=np.float64)
        tau_s = np.clip(tau_s, 1e-8, None)
        log_tau_s = np.log(tau_s).reshape(-1, 1)

        if np.unique(tau_s).size < 2:
            continue

        gmm1 = GaussianMixture(n_components=1, random_state=seed)
        gmm2 = GaussianMixture(n_components=2, random_state=seed)
        gmm1.fit(log_tau_s)
        gmm2.fit(log_tau_s)
        bic1 = float(gmm1.bic(log_tau_s))
        bic2 = float(gmm2.bic(log_tau_s))
        is_multimodal = int(bic2 < bic1)

        z_std = StandardScaler().fit_transform(z_s)
        k_lat = KMeans(n_clusters=2, random_state=seed, n_init=20)
        c_lat = k_lat.fit_predict(z_std)
        k_dur = KMeans(n_clusters=2, random_state=seed, n_init=20)
        c_dur = k_dur.fit_predict(log_tau_s)

        align_acc = _best_binary_acc(c_lat, c_dur)
        ari = float(adjusted_rand_score(c_dur, c_lat))
        nmi = float(normalized_mutual_info_score(c_dur, c_lat))

        tau_c0 = tau_s[c_lat == 0]
        tau_c1 = tau_s[c_lat == 1]
        med0 = float(np.median(tau_c0)) if tau_c0.size > 0 else float("nan")
        med1 = float(np.median(tau_c1)) if tau_c1.size > 0 else float("nan")
        med_ratio = _safe_median_ratio(tau_c0, tau_c1)

        separable = int(
            (align_acc >= float(acc_thresh))
            and (ari >= float(ari_thresh))
            and (med_ratio >= float(ratio_thresh))
        )
        out.append(
            StateResult(
                state=int(s),
                n_events=n,
                bic_1=bic1,
                bic_2=bic2,
                is_multimodal=is_multimodal,
                align_acc=float(align_acc),
                ari=float(ari),
                nmi=float(nmi),
                median_tau_cluster0=med0,
                median_tau_cluster1=med1,
                median_ratio=float(med_ratio),
                cluster0_n=int((c_lat == 0).sum()),
                cluster1_n=int((c_lat == 1).sum()),
                separable=separable,
            )
        )

    return out


def _duration_to_class(tau: np.ndarray, q1: float, q2: float) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64)
    return np.digitize(tau, bins=np.array([q1, q2], dtype=np.float64), right=False).astype(np.int64)


def _state_majority_classifier_fit(y: np.ndarray, s_curr: np.ndarray) -> Tuple[Dict[int, int], int]:
    mapping: Dict[int, int] = {}
    global_majority = int(pd.Series(y).mode().iloc[0])
    for s in sorted(np.unique(s_curr).tolist()):
        ys = y[s_curr == int(s)]
        mapping[int(s)] = int(pd.Series(ys).mode().iloc[0])
    return mapping, global_majority


def _state_majority_predict(mapping: Dict[int, int], global_majority: int, s_curr: np.ndarray) -> np.ndarray:
    pred = [int(mapping.get(int(s), int(global_majority))) for s in s_curr.tolist()]
    return np.asarray(pred, dtype=np.int64)


def _recommendation(
    multimodal_event_fraction: float,
    separable_event_fraction_multimodal: float,
    weighted_ari_multimodal: float,
    acc_global: float,
    acc_state: float,
    acc_logreg: float,
    f1_logreg: float,
) -> str:
    if (
        np.isfinite(multimodal_event_fraction)
        and np.isfinite(separable_event_fraction_multimodal)
        and np.isfinite(weighted_ari_multimodal)
        and multimodal_event_fraction >= 0.35
        and separable_event_fraction_multimodal >= 0.60
        and weighted_ari_multimodal >= 0.22
    ):
        return "State Splitting"

    if (
        np.isfinite(acc_logreg)
        and np.isfinite(acc_state)
        and np.isfinite(acc_global)
        and np.isfinite(f1_logreg)
        and acc_logreg >= max(0.60, acc_state + 0.08, acc_global + 0.10)
        and f1_logreg >= 0.45
    ):
        return "Discrete Binning"

    return "MDN"


def main() -> None:
    args = parse_args()
    seed_everything(args.random_seed)
    os.makedirs(args.results_dir, exist_ok=True)

    print("[state-duration] loading data bundle...")
    bundle = load_dc_loose_bundle(args.dataset_root, use_sensor_2_to_9=True)

    print("[state-duration] loading NFA model...")
    nfa = _load_nfa(
        args=args,
        num_states=len(bundle.state_map),
        input_dim=bundle.feature_dim,
        state_map=bundle.state_map,
    )

    analysis_ds = _select_dataset(bundle, args.analysis_split)
    train_ds = _select_dataset(bundle, args.baseline_train_split)
    test_ds = _select_dataset(bundle, args.baseline_test_split)

    print("[state-duration] extracting analysis split latents...")
    analysis_feat = _extract_split_latents(
        model=nfa,
        dataset=analysis_ds,
        max_events=args.max_events,
        log_every=args.log_every,
        prefix=f"analysis:{args.analysis_split}",
    )

    print("[state-duration] running per-state multimodality alignment...")
    state_rows = _state_multimodality_and_alignment(
        Z=analysis_feat["latent"],
        tau=analysis_feat["tau"],
        s_curr=analysis_feat["s_curr"],
        min_events_per_state=args.min_events_per_state,
        seed=args.random_seed,
        acc_thresh=args.state_acc_thresh,
        ari_thresh=args.state_ari_thresh,
        ratio_thresh=args.state_median_ratio_thresh,
    )
    if not state_rows:
        raise RuntimeError("No states met min sample requirement for analysis.")

    state_df = pd.DataFrame([r.__dict__ for r in state_rows]).sort_values(["n_events", "state"], ascending=[False, True])
    w = state_df["n_events"].to_numpy(dtype=np.float64)
    w = w / np.clip(w.sum(), 1e-12, None)

    multimodal_mask = state_df["is_multimodal"].to_numpy(dtype=bool)
    separable_mask = state_df["separable"].to_numpy(dtype=bool)
    event_total = float(state_df["n_events"].sum())
    multimodal_events = float(state_df.loc[multimodal_mask, "n_events"].sum())
    separable_multimodal_events = float(state_df.loc[multimodal_mask & separable_mask, "n_events"].sum())

    weighted_align_acc = float(np.sum(w * state_df["align_acc"].to_numpy(dtype=np.float64)))
    weighted_ari = float(np.sum(w * state_df["ari"].to_numpy(dtype=np.float64)))
    weighted_nmi = float(np.sum(w * state_df["nmi"].to_numpy(dtype=np.float64)))
    multimodal_event_fraction = float(multimodal_events / max(event_total, 1.0))
    separable_event_fraction_multimodal = (
        float(separable_multimodal_events / max(multimodal_events, 1.0)) if multimodal_events > 0 else float("nan")
    )
    weighted_ari_multimodal = (
        float(
            np.average(
                state_df.loc[multimodal_mask, "ari"].to_numpy(dtype=np.float64),
                weights=state_df.loc[multimodal_mask, "n_events"].to_numpy(dtype=np.float64),
            )
        )
        if multimodal_mask.any()
        else float("nan")
    )

    print("[state-duration] extracting baseline train/test latents...")
    train_feat = _extract_split_latents(
        model=nfa,
        dataset=train_ds,
        max_events=0,
        log_every=args.log_every,
        prefix=f"baseline-train:{args.baseline_train_split}",
    )
    test_feat = _extract_split_latents(
        model=nfa,
        dataset=test_ds,
        max_events=0,
        log_every=args.log_every,
        prefix=f"baseline-test:{args.baseline_test_split}",
    )

    tau_train = train_feat["tau"]
    q1 = float(np.quantile(tau_train, 1.0 / 3.0))
    q2 = float(np.quantile(tau_train, 2.0 / 3.0))
    if q2 <= q1:
        q2 = float(np.nextafter(q1, q1 + 1.0))

    y_train = _duration_to_class(train_feat["tau"], q1=q1, q2=q2)
    y_test = _duration_to_class(test_feat["tau"], q1=q1, q2=q2)

    majority_cls = int(pd.Series(y_train).mode().iloc[0])
    y_pred_global = np.full_like(y_test, fill_value=majority_cls)
    acc_global = float(accuracy_score(y_test, y_pred_global))
    f1_global = float(f1_score(y_test, y_pred_global, average="macro"))

    state_to_cls, global_cls = _state_majority_classifier_fit(y=y_train, s_curr=train_feat["s_curr"])
    y_pred_state = _state_majority_predict(mapping=state_to_cls, global_majority=global_cls, s_curr=test_feat["s_curr"])
    acc_state = float(accuracy_score(y_test, y_pred_state))
    f1_state = float(f1_score(y_test, y_pred_state, average="macro"))

    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, multi_class="multinomial", random_state=args.random_seed)),
        ]
    )
    clf.fit(train_feat["latent"], y_train)
    y_pred_logreg = clf.predict(test_feat["latent"])
    acc_logreg = float(accuracy_score(y_test, y_pred_logreg))
    f1_logreg = float(f1_score(y_test, y_pred_logreg, average="macro"))

    recommendation = _recommendation(
        multimodal_event_fraction=multimodal_event_fraction,
        separable_event_fraction_multimodal=separable_event_fraction_multimodal,
        weighted_ari_multimodal=weighted_ari_multimodal,
        acc_global=acc_global,
        acc_state=acc_state,
        acc_logreg=acc_logreg,
        f1_logreg=f1_logreg,
    )

    summary = {
        "analysis_split": args.analysis_split,
        "analysis_events": int(analysis_feat["latent"].shape[0]),
        "states_analyzed": int(state_df.shape[0]),
        "weighted_align_acc": weighted_align_acc,
        "weighted_ari": weighted_ari,
        "weighted_nmi": weighted_nmi,
        "multimodal_states": int(state_df["is_multimodal"].sum()),
        "multimodal_event_fraction": multimodal_event_fraction,
        "separable_states": int(state_df["separable"].sum()),
        "separable_event_fraction_multimodal": separable_event_fraction_multimodal,
        "weighted_ari_multimodal": weighted_ari_multimodal,
        "quantile_bins": {
            "class_0": [0.0, q1],
            "class_1": [q1, q2],
            "class_2": [q2, float("inf")],
        },
        "baseline": {
            "train_split": args.baseline_train_split,
            "test_split": args.baseline_test_split,
            "global_majority_accuracy": acc_global,
            "global_majority_macro_f1": f1_global,
            "state_majority_accuracy": acc_state,
            "state_majority_macro_f1": f1_state,
            "latent_logreg_accuracy": acc_logreg,
            "latent_logreg_macro_f1": f1_logreg,
        },
        "recommendation": recommendation,
    }

    state_csv = os.path.join(args.results_dir, "state_duration_subcluster_report.csv")
    summary_json = os.path.join(args.results_dir, "state_duration_multimodality_summary.json")
    summary_md = os.path.join(args.results_dir, "state_duration_multimodality_report.md")

    state_df.to_csv(state_csv, index=False)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "summary": summary}, f, ensure_ascii=False, indent=2)

    report_lines = [
        "# State-Duration Multimodality and Split Potential",
        "",
        "## Step 1: Temporal-Latent Correlation Check",
        "",
        f"- Analysis split: `{args.analysis_split}`",
        f"- Events analyzed: `{summary['analysis_events']}`",
        f"- States analyzed (min events/state={args.min_events_per_state}): `{summary['states_analyzed']}`",
        f"- Multimodal states (BIC 2-comp < 1-comp): `{summary['multimodal_states']}`",
        f"- Multimodal event fraction: `{summary['multimodal_event_fraction']:.4f}`",
        f"- Weighted latent-vs-duration alignment accuracy (k=2): `{summary['weighted_align_acc']:.4f}`",
        f"- Weighted ARI (all states): `{summary['weighted_ari']:.4f}`",
        f"- Weighted ARI (multimodal states only): `{summary['weighted_ari_multimodal']:.4f}`",
        f"- Separable event fraction within multimodal states: `{summary['separable_event_fraction_multimodal']:.4f}`",
        "",
        "## Step 2: Quantile-based 3-Class Timing Baseline",
        "",
        f"- Bins from `{args.baseline_train_split}` tau quantiles:",
        f"  - Class 0: `[0, {q1:.6f})`",
        f"  - Class 1: `[{q1:.6f}, {q2:.6f})`",
        f"  - Class 2: `[{q2:.6f}, +inf)`",
        f"- Evaluation split: `{args.baseline_test_split}`",
        f"- Global majority accuracy / macro-F1: `{acc_global:.4f}` / `{f1_global:.4f}`",
        f"- State-majority accuracy / macro-F1: `{acc_state:.4f}` / `{f1_state:.4f}`",
        f"- Latent logistic-regression accuracy / macro-F1: `{acc_logreg:.4f}` / `{f1_logreg:.4f}`",
        "",
        "## Recommendation",
        "",
        f"Recommended path: **{recommendation}**",
    ]
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print("[state-duration] saved:")
    print(f"  - {state_csv}")
    print(f"  - {summary_json}")
    print(f"  - {summary_md}")
    print(f"[state-duration] recommendation: {recommendation}")


if __name__ == "__main__":
    main()
