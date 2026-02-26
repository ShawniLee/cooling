#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-click runner for NFA-ODE + B1/B2/B3 on experiments B, C and D."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict

# Compatibility guard for restricted containers where OpenMP shared memory is blocked.
os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from data.loader import load_dc_loose_bundle
from experiments.anomaly_detection import (
    run_experiment_b_timing_only,
    run_experiment_d_absolute_offset,
    run_score_ablation,
)
from experiments.model_comparison import run_model_comparison
from models.baselines import DiscreteEncoderBaseline, NaiveODEBaseline, SemiMarkovBaseline
from models.nfa_ode_seq_wrapper import NFAODESequenceWrapper


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_float_list(csv_text: str) -> list[float]:
    vals = []
    for part in csv_text.split(","):
        p = part.strip()
        if not p:
            continue
        vals.append(float(p))
    if not vals:
        raise ValueError(f"Invalid empty float list: {csv_text}")
    return vals


def parse_optional_float_list(csv_text: str) -> list[float] | None:
    if csv_text.strip() == "":
        return None
    return parse_float_list(csv_text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NFA-ODE and baselines on experiments B/C/D")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38",
        help="Path to DC loose-split dataset root",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=os.path.join(THIS_DIR, "results"),
        help="Directory to save outputs",
    )
    parser.add_argument("--seed", type=int, default=20260221)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--nfa-checkpoint",
        type=str,
        default="/data/Code/cooling/results/nfa_npz_retrain_h10_logits_prior/best_model.pt",
        help="Pretrained NFA-ODE checkpoint path (used directly, no NFA training).",
    )
    parser.add_argument(
        "--nfa-history-len",
        type=int,
        default=-1,
        help="Override NFA posterior history length. <=0 means use checkpoint args.history_len.",
    )
    parser.add_argument(
        "--stateless-eval",
        action="store_true",
        help="Evaluate NFA-ODE without historical posterior aggregation (segment-independent state0).",
    )

    parser.add_argument("--epochs-nfa", type=int, default=5)
    parser.add_argument("--epochs-b2", type=int, default=8)
    parser.add_argument("--epochs-b3", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--baseline-ckpt-dir",
        type=str,
        default="",
        help="Directory for B1/B2/B3 checkpoints (default: <results-dir>/baseline_ckpts).",
    )
    parser.add_argument("--b1-checkpoint", type=str, default="", help="Optional explicit checkpoint path for B1.")
    parser.add_argument("--b2-checkpoint", type=str, default="", help="Optional explicit checkpoint path for B2.")
    parser.add_argument("--b3-checkpoint", type=str, default="", help="Optional explicit checkpoint path for B3.")
    parser.add_argument(
        "--reuse-baselines",
        action="store_true",
        help="Reuse existing B1/B2/B3 checkpoints when available; missing ones will be trained.",
    )
    parser.add_argument(
        "--reuse-baselines-strict",
        action="store_true",
        help="With --reuse-baselines, require all baseline checkpoints to exist.",
    )
    parser.add_argument(
        "--no-save-baselines",
        action="store_true",
        help="Disable saving B1/B2/B3 checkpoints after fit/load.",
    )

    parser.add_argument("--b2-encoder", type=str, choices=["gru", "transformer"], default="gru")
    parser.add_argument("--beta", type=float, default=0.05, help="FPR threshold for detection-rate metric")
    parser.add_argument(
        "--anomaly-score-mode",
        type=str,
        choices=["dir_only", "time_only", "dir_plus_time"],
        default="dir_plus_time",
        help="Score composition mode used by Experiment B/D.",
    )
    parser.add_argument(
        "--expb-early-factors",
        type=str,
        default="0.60,0.75,0.90",
        help="Comma-separated tau scale factors (<1) for early-jump sensitivity in Experiment B.",
    )
    parser.add_argument(
        "--expb-late-factors",
        type=str,
        default="1.10,1.25,1.50",
        help="Comma-separated tau scale factors (>1) for late-jump sensitivity in Experiment B.",
    )
    parser.add_argument(
        "--expd-early-offsets",
        type=str,
        default="",
        help="Comma-separated absolute cut offsets (seconds) for early-jump Experiment D. Empty => adaptive.",
    )
    parser.add_argument(
        "--expd-late-offsets",
        type=str,
        default="",
        help="Comma-separated absolute extension offsets (seconds) for late-hold Experiment D. Empty => adaptive.",
    )
    parser.add_argument(
        "--expd-adaptive-ratios",
        type=str,
        default="0.10,0.20,0.40",
        help="Ratios * tau_median used when expd offsets are empty.",
    )
    parser.add_argument(
        "--expd-late-noise-scale",
        type=float,
        default=0.01,
        help="Noise scale for late-hold synthetic perturbation in Experiment D.",
    )
    parser.add_argument(
        "--log-every-batches",
        type=int,
        default=10,
        help="Progress log interval during predict/eval (in batches).",
    )
    parser.add_argument(
        "--skip-score-ablation",
        action="store_true",
        help="Skip score ablation (dir-only/time-only/dir+time) experiment.",
    )
    parser.add_argument(
        "--score-ablation-eval-split",
        type=str,
        choices=["val", "test_negative"],
        default="test_negative",
        help="Evaluation split for score ablation.",
    )
    parser.add_argument(
        "--exp-c-eval-split",
        type=str,
        choices=["val", "test_negative"],
        default="test_negative",
        help="Evaluation split for Experiment C model comparison.",
    )
    parser.add_argument(
        "--only-score-ablation",
        action="store_true",
        help="Lightweight mode: run only score ablation and skip Experiments B/C/D.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.only_score_ablation and args.skip_score_ablation:
        raise ValueError("--only-score-ablation conflicts with --skip-score-ablation")
    seed_everything(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)
    cuda_available = torch.cuda.is_available()
    if not os.path.exists(args.nfa_checkpoint):
        raise FileNotFoundError(f"NFA checkpoint not found: {args.nfa_checkpoint}")
    nfa_ckpt_meta = torch.load(args.nfa_checkpoint, map_location="cpu")
    nfa_ckpt_args = nfa_ckpt_meta.get("args", {}) if isinstance(nfa_ckpt_meta, dict) else {}
    nfa_k_h = int(nfa_ckpt_args.get("k_h", 10))
    nfa_history_len = int(
        args.nfa_history_len if int(args.nfa_history_len) > 0 else nfa_ckpt_args.get("history_len", nfa_k_h)
    )
    nfa_state_emb_dim = int(nfa_ckpt_args.get("state_emb_dim", 8))
    nfa_ode_scheme = str(nfa_ckpt_args.get("ode_scheme", "euler"))

    print("[main] loading dataset...")
    bundle = load_dc_loose_bundle(args.dataset_root, use_sensor_2_to_9=True)

    num_states = len(bundle.state_map)
    input_dim = bundle.feature_dim
    nfa_device = args.device if (args.device != "cuda" or cuda_available) else "cpu"
    baseline_device = "cuda" if cuda_available else "cpu"
    print(
        f"[main] device plan: nfa_device={nfa_device}, "
        f"baseline_device={baseline_device}, cuda_available={cuda_available}"
    )

    print("[main] building models...")
    nfa = NFAODESequenceWrapper(
        num_states=num_states,
        input_dim=input_dim,
        history_len=nfa_history_len,
        k_h=nfa_k_h,
        state_emb_dim=nfa_state_emb_dim,
        ode_scheme=nfa_ode_scheme,
        device=nfa_device,
        stateless_eval=bool(args.stateless_eval),
    )
    print("[main] loading pretrained NFA-ODE checkpoint (skip NFA training)...")
    nfa.load_pretrained_checkpoint(
        checkpoint_path=args.nfa_checkpoint,
        local_state_map=bundle.state_map,
    )

    b1 = SemiMarkovBaseline(num_states=num_states)
    b2 = DiscreteEncoderBaseline(
        input_dim=input_dim,
        num_states=num_states,
        encoder_type=args.b2_encoder,
        d_model=64,
        n_layers=2,
        device=baseline_device,
    )
    b3 = NaiveODEBaseline(input_dim=input_dim, num_states=num_states, hidden_dim=64, device=baseline_device)

    baseline_ckpt_dir = args.baseline_ckpt_dir if args.baseline_ckpt_dir else os.path.join(args.results_dir, "baseline_ckpts")
    b1_ckpt = args.b1_checkpoint if args.b1_checkpoint else os.path.join(baseline_ckpt_dir, "b1_semimarkov.pt")
    b2_ckpt = args.b2_checkpoint if args.b2_checkpoint else os.path.join(baseline_ckpt_dir, "b2_discrete.pt")
    b3_ckpt = args.b3_checkpoint if args.b3_checkpoint else os.path.join(baseline_ckpt_dir, "b3_naiveode.pt")
    print(f"[main] baseline checkpoints: B1={b1_ckpt}, B2={b2_ckpt}, B3={b3_ckpt}")

    b1_loaded = False
    b2_loaded = False
    b3_loaded = False
    if args.only_score_ablation and not args.reuse_baselines:
        print("[main] --only-score-ablation set: enabling --reuse-baselines automatically")
        args.reuse_baselines = True

    if args.reuse_baselines:
        print("[main] attempting to reuse existing baseline checkpoints...")
        if os.path.exists(b1_ckpt):
            b1.load_checkpoint(b1_ckpt)
            b1_loaded = True
        if os.path.exists(b2_ckpt):
            b2.load_checkpoint(b2_ckpt)
            b2_loaded = True
        if os.path.exists(b3_ckpt):
            b3.load_checkpoint(b3_ckpt)
            b3_loaded = True
        if args.reuse_baselines_strict and not (b1_loaded and b2_loaded and b3_loaded):
            raise FileNotFoundError(
                "[main] --reuse-baselines-strict is set, but some checkpoints are missing: "
                f"B1_exists={b1_loaded}, B2_exists={b2_loaded}, B3_exists={b3_loaded}"
            )

    if args.only_score_ablation:
        if not b1_loaded:
            print(f"[main] lightweight mode: skip B1 (checkpoint missing: {b1_ckpt})")
        if not b2_loaded:
            print(f"[main] lightweight mode: skip B2 (checkpoint missing: {b2_ckpt})")
        if not b3_loaded:
            print(f"[main] lightweight mode: skip B3 (checkpoint missing: {b3_ckpt})")
    else:
        if not b1_loaded:
            print("[main] fitting B1...")
            b1.fit(bundle.train)
        else:
            print("[main] skip fitting B1 (loaded from checkpoint)")

        if not b2_loaded:
            print(f"[main] fitting B2 ({args.b2_encoder})...")
            b2.fit(
                train_dataset=bundle.train,
                val_dataset=bundle.val,
                epochs=args.epochs_b2,
                batch_size=args.batch_size,
                lr=args.lr,
                num_workers=args.num_workers,
            )
        else:
            print("[main] skip fitting B2 (loaded from checkpoint)")

        if not b3_loaded:
            print("[main] fitting B3...")
            b3.fit(
                train_dataset=bundle.train,
                val_dataset=bundle.val,
                epochs=args.epochs_b3,
                batch_size=args.batch_size,
                lr=args.lr,
                num_workers=args.num_workers,
            )
        else:
            print("[main] skip fitting B3 (loaded from checkpoint)")

        if not args.no_save_baselines:
            b1.save_checkpoint(b1_ckpt)
            b2.save_checkpoint(b2_ckpt)
            b3.save_checkpoint(b3_ckpt)

    models: Dict[str, object] = {"NFA-ODE": nfa}
    if b1_loaded or not args.only_score_ablation:
        models["B1-SemiMarkov"] = b1
    if b2_loaded or not args.only_score_ablation:
        models[f"B2-{args.b2_encoder}"] = b2
    if b3_loaded or not args.only_score_ablation:
        models["B3-NaiveODE"] = b3

    early_factors = parse_float_list(args.expb_early_factors)
    late_factors = parse_float_list(args.expb_late_factors)
    expd_early_offsets = parse_optional_float_list(args.expd_early_offsets)
    expd_late_offsets = parse_optional_float_list(args.expd_late_offsets)
    expd_adaptive_ratios = parse_float_list(args.expd_adaptive_ratios)

    exp_b_df = None
    exp_d_df = None
    exp_c_df = None
    exp_c_csv = os.path.join(args.results_dir, "exp_C_comparison.csv")

    if not args.only_score_ablation:
        print("[main] running Experiment B-opt (timing-only anomaly sensitivity)...")
        exp_b_df = run_experiment_b_timing_only(
            models=models,
            reference_dataset=bundle.val,
            results_dir=args.results_dir,
            beta=args.beta,
            batch_size=args.batch_size,
            early_factors=early_factors,
            late_factors=late_factors,
            log_every_batches=args.log_every_batches,
            score_mode=args.anomaly_score_mode,
        )

        print("[main] running Experiment D-opt (absolute offset sensitivity)...")
        exp_d_df = run_experiment_d_absolute_offset(
            models=models,
            reference_dataset=bundle.val,
            results_dir=args.results_dir,
            beta=args.beta,
            batch_size=args.batch_size,
            early_offsets=expd_early_offsets,
            late_offsets=expd_late_offsets,
            adaptive_offset_ratios=expd_adaptive_ratios,
            late_noise_scale=args.expd_late_noise_scale,
            log_every_batches=args.log_every_batches,
            score_mode=args.anomaly_score_mode,
        )

        print("[main] running Experiment C (model comparison)...")
        exp_c_eval_dataset = bundle.test_negative if args.exp_c_eval_split == "test_negative" else bundle.val
        exp_c_df = run_model_comparison(
            models=models,
            eval_dataset=exp_c_eval_dataset,
            output_csv=exp_c_csv,
            batch_size=args.batch_size,
            log_every_batches=args.log_every_batches,
        )
    else:
        print("[main] lightweight mode: skip Experiments B/C/D")

    exp_score_ablation_df = None
    if args.skip_score_ablation:
        print("[main] --skip-score-ablation set: skipping Score Ablation")
    else:
        print("[main] running Score Ablation (dir-only / time-only / dir+time)...")
        score_eval_dataset = bundle.test_negative if args.score_ablation_eval_split == "test_negative" else bundle.val
        exp_score_ablation_df = run_score_ablation(
            models=models,
            reference_dataset=bundle.val,
            eval_dataset=score_eval_dataset,
            results_dir=args.results_dir,
            beta=args.beta,
            batch_size=args.batch_size,
            log_every_batches=args.log_every_batches,
        )

    summary = {
        "dataset_root": args.dataset_root,
        "results_dir": args.results_dir,
        "nfa_checkpoint": args.nfa_checkpoint,
        "nfa_history_len": nfa_history_len,
        "stateless_eval": bool(args.stateless_eval),
        "anomaly_score_mode": args.anomaly_score_mode,
        "expb_early_factors": early_factors,
        "expb_late_factors": late_factors,
        "expd_early_offsets": expd_early_offsets,
        "expd_late_offsets": expd_late_offsets,
        "expd_adaptive_ratios": expd_adaptive_ratios,
        "expd_late_noise_scale": args.expd_late_noise_scale,
        "baseline_ckpt_dir": baseline_ckpt_dir,
        "b1_checkpoint": b1_ckpt,
        "b2_checkpoint": b2_ckpt,
        "b3_checkpoint": b3_ckpt,
        "reuse_baselines": bool(args.reuse_baselines),
        "reuse_baselines_strict": bool(args.reuse_baselines_strict),
        "saved_baselines": bool(not args.no_save_baselines),
        "num_states": num_states,
        "feature_dim": input_dim,
        "models": list(models.keys()),
        "only_score_ablation": bool(args.only_score_ablation),
        "skip_score_ablation": bool(args.skip_score_ablation),
        "exp_B_rows": 0 if exp_b_df is None else len(exp_b_df),
        "exp_D_rows": 0 if exp_d_df is None else len(exp_d_df),
        "exp_C_rows": 0 if exp_c_df is None else len(exp_c_df),
        "exp_c_eval_split": args.exp_c_eval_split,
        "score_ablation_eval_split": args.score_ablation_eval_split,
        "exp_score_ablation_rows": 0 if exp_score_ablation_df is None else len(exp_score_ablation_df),
    }
    summary_path = os.path.join(args.results_dir, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[main] done.")
    if not args.only_score_ablation:
        print(f"  - {os.path.join(args.results_dir, 'exp_B_anomaly_metrics.csv')}")
        print(f"  - {os.path.join(args.results_dir, 'exp_B_timing_only_metrics.csv')}")
        print(f"  - {os.path.join(args.results_dir, 'exp_B_timing_only_detail.csv')}")
        print(f"  - {os.path.join(args.results_dir, 'exp_B_timing_only_sensitivity.png')}")
        print(f"  - {os.path.join(args.results_dir, 'exp_B_timing_only_pair_auc.png')}")
        print(f"  - {os.path.join(args.results_dir, 'exp_D_absolute_offset_metrics.csv')}")
        print(f"  - {os.path.join(args.results_dir, 'exp_D_absolute_offset_detail.csv')}")
        print(f"  - {os.path.join(args.results_dir, 'exp_D_absolute_offset_sensitivity.png')}")
    if not args.skip_score_ablation:
        print(f"  - {os.path.join(args.results_dir, 'exp_score_ablation.csv')}")
    if (not args.no_save_baselines) and (not args.only_score_ablation):
        print(f"  - {b1_ckpt}")
        print(f"  - {b2_ckpt}")
        print(f"  - {b3_ckpt}")
    if not args.only_score_ablation:
        print(f"  - {exp_c_csv}")
    print(f"  - {summary_path}")


if __name__ == "__main__":
    main()
