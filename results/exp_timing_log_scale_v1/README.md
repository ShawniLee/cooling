# Stage 2.5 - Timing Log-Scale Validation (exp_timing_log_scale_v1)

## Save Dir
`/data/Code/cooling/results/exp_timing_log_scale_v1`

## Goal
Validate whether applying `log1p(dt)` to dwell-time targets mitigates timing negative optimization while preserving transition quality.

## Quick Verification Command (test only, no extra training)
Run from experiment branch worktree:

```bash
cd /tmp/cooling-exp-timing-log-scale-v1 && \
KMP_USE_SHM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=2 \
python train_with_prob_heads.py \
  --train-dir /data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38/train \
  --val-dir /data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38/val \
  --test-dir /data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38/test_negative \
  --file-pattern '*.npz' \
  --epochs 9 \
  --batch-size 128 \
  --history-len 10 \
  --k-h 20 \
  --state-emb-dim 8 \
  --ode-scheme euler \
  --lr 1e-3 \
  --gamma1 1.0 \
  --gamma2 1.0 \
  --cuda \
  --resume \
  --save-dir /data/Code/cooling/results/exp_timing_log_scale_v1
```

Why this is test-only: `last_checkpoint.pt` is at epoch 9, and with `--epochs 9 --resume` the training loop is skipped (`start_epoch=10 > epochs`), then the script runs final test evaluation.

## Observed Evidence (from current logs)
- Compression check: `Raw DT range: [0.009995, 29.400002] -> Log-Scale range: [0.009945, 3.414443]`
- Val transition accuracy (`trans_acc`): ~`0.8189` (>= 0.80) across epochs 3-9
- Val timing loss (`tau`): `1.7967 -> 1.7492` (steady decline over epochs 1-9)

## Criteria Verdict
- `trans_acc > 0.80`: **Pass**
- `tau_loss` declines steadily: **Pass**
