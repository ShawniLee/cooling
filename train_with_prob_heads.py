#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_with_prob_heads.py
=========================

Train AJ-MIMO with probability heads using sequence-level training.

Key features:
- Reads already-extracted CSV files directly (no zip extraction logic).
- Supports either explicit train/val/test directories or automatic split.
- Uses no-grad posterior initialization to reduce graph size and memory.
- Reports systematic metrics for train/val/test, including transition accuracy.
"""

import argparse
import contextlib
import glob
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, Subset

# -----------------------------------------------------------------------------
# Append the cooling-master directory to sys.path so we can import aj_ode
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
COOLING_MASTER_DIR = os.path.join(CURRENT_DIR, 'cooling-master')
import sys
if COOLING_MASTER_DIR not in sys.path:
    sys.path.append(COOLING_MASTER_DIR)

from aj_ode.model_aj import AJ_MIMO


def maybe_import_torchdiffeq() -> bool:
    """Import torchdiffeq; if unavailable, register a simple Euler stub."""
    try:
        import torchdiffeq  # noqa: F401
        return True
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
        sys.modules['torchdiffeq'] = torchdiffeq_stub
        return False


class DCSequenceDataset(Dataset):
    """Dataset for hydraulic DC sequences from CSV or NPZ files."""

    def __init__(
        self,
        data_dir: str,
        sensor_start: int = 2,
        sensor_end: int = 9,
        max_files: int = 0,
        seq_stride: int = 1,
        max_seq_len: int = 0,
        file_pattern: str = '*',
        input_format: str = 'auto',
        state_map: Optional[Dict[int, int]] = None,
        verbose: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.sensor_start = sensor_start
        self.sensor_end = sensor_end
        self.seq_stride = max(1, seq_stride)
        self.max_seq_len = max(0, max_seq_len)
        self.input_format = input_format.lower()
        self.verbose = verbose
        if self.input_format not in ('auto', 'csv', 'npz'):
            raise ValueError(f'Unsupported input_format={input_format}; expected auto/csv/npz')

        all_paths = sorted(glob.glob(os.path.join(self.data_dir, '**', file_pattern), recursive=True))
        data_paths = []
        for path in all_paths:
            if not os.path.isfile(path):
                continue
            ext = os.path.splitext(path)[1].lower()
            if self.input_format == 'csv' and ext != '.csv':
                continue
            if self.input_format == 'npz' and ext != '.npz':
                continue
            if self.input_format == 'auto' and ext not in ('.csv', '.npz'):
                continue
            data_paths.append(path)

        if not data_paths:
            raise RuntimeError(
                f'No data files found in {self.data_dir} with pattern {file_pattern} and format={self.input_format}'
            )
        if max_files > 0:
            data_paths = data_paths[:max_files]

        raw_sequences = []
        unique_states = set()
        skipped_short = 0
        for data_path in data_paths:
            t, x, y, dt, states = self._load_file(data_path)
            if len(t) < 2:
                skipped_short += 1
                continue
            raw_sequences.append((t, x, y, dt, states))
            unique_states.update(states.tolist())

        if not raw_sequences:
            raise RuntimeError('No valid sequences available after preprocessing')

        if state_map is None:
            self.state_map = {int(s): i for i, s in enumerate(sorted(unique_states))}
        else:
            self.state_map = state_map
            missing_states = sorted({int(s) for s in unique_states} - set(self.state_map.keys()))
            if missing_states:
                raise RuntimeError(
                    f'Found states in {data_dir} that are not in train state map: {missing_states}. '
                    f'Please ensure train split covers all states.'
                )

        self.sequences: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.lengths: List[int] = []
        for t, x, y, dt, states in raw_sequences:
            remapped = np.array([self.state_map[int(s)] for s in states], dtype=np.int64)
            x_t = torch.tensor(x, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.float32)
            dt_t = torch.tensor(dt, dtype=torch.float32).unsqueeze(-1)
            s_t = torch.tensor(remapped, dtype=torch.long).unsqueeze(-1)
            self.sequences.append((x_t, y_t, dt_t, s_t))
            self.lengths.append(int(x_t.shape[0]))

        if self.verbose:
            print(
                f'[dataset] {data_dir}: files={len(data_paths)}, '
                f'valid_sequences={len(self.sequences)}, skipped_short={skipped_short}'
            )

    def _load_file(self, path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ext = os.path.splitext(path)[1].lower()
        if ext == '.csv':
            return self._load_csv(path)
        if ext == '.npz':
            return self._load_npz(path)
        raise RuntimeError(f'Unsupported data file extension: {path}')

    def _load_csv(self, csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        df = pd.read_csv(csv_path)
        if self.seq_stride > 1:
            df = df.iloc[::self.seq_stride].reset_index(drop=True)
        if self.max_seq_len > 0:
            df = df.iloc[:self.max_seq_len].reset_index(drop=True)

        t = df['t'].astype(float).values
        if len(t) >= 2:
            dt = np.diff(t, prepend=t[0])
            dt[0] = dt[1]
        elif len(t) == 1:
            dt = np.array([0.0], dtype=np.float64)
        else:
            dt = np.array([], dtype=np.float64)
        dt = dt.astype(np.float64)
        dt[dt <= 0] = 1e-6

        x_cols = [f'Sensor {i}' for i in range(self.sensor_start, self.sensor_end + 1)]
        x = df[x_cols].astype(float).values
        y = df[['Sensor 1']].astype(float).values
        states = df['State'].astype(int).values
        return t, x, y, dt, states

    def _load_npz(self, npz_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        arr = np.load(npz_path)
        required_keys = {'t', 'sensors', 'state'}
        missing = sorted(required_keys - set(arr.files))
        if missing:
            raise RuntimeError(f'NPZ missing keys {missing}: {npz_path}')

        t = arr['t'].astype(np.float64)
        sensors = arr['sensors'].astype(np.float64)
        states = arr['state'].astype(np.int64)

        if self.seq_stride > 1:
            t = t[::self.seq_stride]
            sensors = sensors[::self.seq_stride]
            states = states[::self.seq_stride]
        if self.max_seq_len > 0:
            t = t[:self.max_seq_len]
            sensors = sensors[:self.max_seq_len]
            states = states[:self.max_seq_len]

        if len(t) >= 2:
            dt = np.diff(t, prepend=t[0])
            dt[0] = dt[1]
        elif len(t) == 1:
            dt = np.array([0.0], dtype=np.float64)
        else:
            dt = np.array([], dtype=np.float64)
        dt = dt.astype(np.float64)
        dt[dt <= 0] = 1e-6

        if sensors.ndim != 2 or sensors.shape[1] < 2:
            raise RuntimeError(f'Invalid sensors array shape in {npz_path}: {sensors.shape}')
        feature_start = max(0, self.sensor_start - 1)
        feature_end = min(sensors.shape[1], self.sensor_end)
        if feature_start >= feature_end:
            raise RuntimeError(
                f'Invalid feature slice [{feature_start}:{feature_end}] for sensors shape {sensors.shape} in {npz_path}'
            )
        x = sensors[:, feature_start:feature_end]
        y = sensors[:, :1]
        return t, x, y, dt, states

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.sequences[idx]


def compute_global_y_stats(dataset: Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Compute target mean/std from a generic Dataset/Subset of sequences."""
    ys: List[torch.Tensor] = []
    for i in range(len(dataset)):
        _, y, _, _ = dataset[i]
        ys.append(y)
    all_y = torch.cat(ys, dim=0)
    y_mean = all_y.mean(dim=0).cpu().numpy()
    y_std = all_y.std(dim=0, unbiased=False).cpu().numpy() + 1e-6
    return y_mean, y_std


class MixtureLogNormalNLL(nn.Module):
    """Stable NLL for a 2-component Log-Normal MDN."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.log2pi = float(np.log(2.0 * np.pi))

    def forward(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        # params layout: [log_pi(2), mu(2), sigma(2)]
        log_pi = params[:, 0:2]
        mu = params[:, 2:4]
        sigma = params[:, 4:6]

        log_pi = F.log_softmax(log_pi, dim=-1)
        sigma = torch.clamp(sigma, min=1e-3, max=10.0)

        tau_safe = tau.clamp_min(self.eps)
        log_tau = torch.log(tau_safe).unsqueeze(-1)
        z = (log_tau - mu) / (sigma + self.eps)

        # log p(tau | mu, sigma) for LogNormal:
        # -log(tau) - log(sigma) - 0.5*log(2*pi) - 0.5*z^2
        component_log_pdf = (
            -log_tau
            - torch.log(sigma + self.eps)
            - 0.5 * self.log2pi
            - 0.5 * z.square()
        )
        mix_log_pdf = torch.logsumexp(log_pi + component_log_pdf, dim=-1)
        return -mix_log_pdf.mean()


def build_model(
    num_states: int,
    k_in: int,
    k_out: int,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    k_h: int = 20,
    state_emb_dim: int = 8,
    ode_scheme: str = 'euler',
) -> AJ_MIMO:
    """Construct AJ_MIMO with probability heads."""
    odes_para = []
    for i in range(num_states):
        odes_para.append({
            'name': f'state-{i}',
            'cell': 'gru',
            'y_type': ['d'],
            'state_emb_dim': state_emb_dim,
        })
    model = AJ_MIMO(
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
        cell_type='merge',
    )
    return model


def construct_transition_and_dwell_labels(
    states: torch.Tensor,
    dt: torch.Tensor,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct transition labels and dwell-time targets."""
    seq_len = states.shape[0]
    transition_labels = torch.full((seq_len,), ignore_index, dtype=torch.long)
    dwell_times = torch.zeros((seq_len,), dtype=dt.dtype)

    seg_start = 0
    for i in range(1, seq_len):
        if states[i] != states[i - 1]:
            transition_labels[i] = states[i].item()
            dwell_times[i] = dt[seg_start:i].sum().item()
            seg_start = i
    return transition_labels, dwell_times


def get_sequence_lengths(dataset: Dataset) -> List[int]:
    """Return sequence lengths for Dataset/Subset without materializing new tensors."""
    if isinstance(dataset, Subset):
        base_lengths = get_sequence_lengths(dataset.dataset)
        return [int(base_lengths[i]) for i in dataset.indices]

    lengths = getattr(dataset, 'lengths', None)
    if lengths is not None:
        return [int(v) for v in lengths]

    seq_lengths: List[int] = []
    for i in range(len(dataset)):
        x, _, _, _ = dataset[i]
        seq_lengths.append(int(x.shape[0]))
    return seq_lengths


def build_length_bucketed_batches(
    num_items: int,
    batch_size: int,
    lengths: Sequence[int],
    shuffle: bool,
    bucket_size_multiplier: int,
    seed: int,
) -> List[List[int]]:
    """Create mini-batches with optional length bucketing to reduce padding waste."""
    if batch_size <= 0:
        raise ValueError(f'batch_size must be > 0, got {batch_size}')
    if num_items <= 0:
        return []

    rng = np.random.default_rng(seed)
    indices = np.arange(num_items)
    if shuffle:
        rng.shuffle(indices)

    pool_size = max(batch_size, batch_size * max(1, bucket_size_multiplier))
    batches: List[List[int]] = []
    for start in range(0, num_items, pool_size):
        pool = indices[start:start + pool_size].tolist()
        pool.sort(key=lambda i: int(lengths[i]), reverse=True)
        for j in range(0, len(pool), batch_size):
            batch = pool[j:j + batch_size]
            if batch:
                batches.append(batch)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate_padded_batch(
    samples: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences into one batch tensor."""
    x_list = [s[0] for s in samples]
    y_list = [s[1] for s in samples]
    dt_list = [s[2] for s in samples]
    states_list = [s[3] for s in samples]
    lengths = torch.tensor([int(x.shape[0]) for x in x_list], dtype=torch.long)

    x_pad = torch.nn.utils.rnn.pad_sequence(x_list, batch_first=True, padding_value=0.0)
    y_pad = torch.nn.utils.rnn.pad_sequence(y_list, batch_first=True, padding_value=0.0)
    dt_pad = torch.nn.utils.rnn.pad_sequence(dt_list, batch_first=True, padding_value=0.0)
    states_pad = torch.nn.utils.rnn.pad_sequence(states_list, batch_first=True, padding_value=0)
    return x_pad, y_pad, dt_pad, states_pad, lengths


def construct_transition_and_dwell_labels_batch(
    states: torch.Tensor,
    dt: torch.Tensor,
    lengths: torch.Tensor,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct transition labels and dwell targets for a padded batch."""
    batch_size, seq_len, _ = states.shape
    labels = torch.full((batch_size, seq_len), ignore_index, dtype=torch.long, device=states.device)
    dwell_times = torch.zeros((batch_size, seq_len), dtype=dt.dtype, device=dt.device)

    for b in range(batch_size):
        valid_len = int(lengths[b].item())
        if valid_len <= 1:
            continue
        state_seq = states[b, :valid_len, 0]
        dt_seq = dt[b, :valid_len, 0]
        transition_mask = state_seq[1:] != state_seq[:-1]
        if not bool(transition_mask.any().item()):
            continue
        transition_idx = torch.nonzero(transition_mask, as_tuple=False).squeeze(-1) + 1
        labels[b, transition_idx] = state_seq[transition_idx]

        prefix_sum = torch.cat([dt_seq.new_zeros(1), torch.cumsum(dt_seq, dim=0)], dim=0)
        prev_transition_idx = torch.cat([transition_idx.new_zeros(1), transition_idx[:-1]], dim=0)
        dwell_times[b, transition_idx] = prefix_sum[transition_idx] - prefix_sum[prev_transition_idx]

    return labels, dwell_times


def collect_transition_counts(dataset: Dataset, num_states: int) -> Tuple[torch.Tensor, int]:
    """Count changed-state transitions on a sequence dataset."""
    counts = torch.zeros((num_states, num_states), dtype=torch.float64)
    total_events = 0

    for i in range(len(dataset)):
        _, _, _, states = dataset[i]
        state_seq = states.squeeze(-1).long()
        if state_seq.numel() <= 1:
            continue
        prev = state_seq[:-1]
        nxt = state_seq[1:]
        changed = nxt != prev
        if not bool(changed.any().item()):
            continue

        from_states = prev[changed].cpu()
        to_states = nxt[changed].cpu()
        flat_idx = from_states * num_states + to_states
        bincount = torch.bincount(flat_idx, minlength=num_states * num_states).to(torch.float64)
        counts += bincount.view(num_states, num_states)
        total_events += int(changed.sum().item())

    return counts, total_events


def estimate_transition_log_prior(counts: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Build row-wise smoothed log transition priors from counts."""
    if alpha <= 0:
        raise ValueError(f'transition prior alpha must be > 0, got {alpha}')
    smooth = counts + float(alpha)
    probs = smooth / smooth.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.log(probs).to(torch.float32)


def initialize_transition_prior_logits(model: AJ_MIMO, log_prior: torch.Tensor) -> bool:
    """Copy transition log-prior into available probability heads."""
    applied = False
    for ode_attr in ('aj_odes_forward', 'aj_odes_posterior'):
        ode_net = getattr(model, ode_attr, None)
        if ode_net is None:
            continue
        prob_heads = getattr(ode_net, 'prob_heads', None)
        if prob_heads is None:
            continue
        trans_prior = getattr(prob_heads, 'trans_prior', None)
        if isinstance(trans_prior, nn.Embedding):
            with torch.no_grad():
                trans_prior.weight.copy_(
                    log_prior.to(device=trans_prior.weight.device, dtype=trans_prior.weight.dtype)
                )
            applied = True
    return applied


def split_indices(
    num_items: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices into train/val/test by ratio."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f'train/val/test ratios must sum to 1.0, got {ratio_sum:.6f}')
    if num_items < 3:
        raise ValueError(f'Need at least 3 sequences for split, got {num_items}')

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_items)

    n_train = int(num_items * train_ratio)
    n_val = int(num_items * val_ratio)
    n_test = num_items - n_train - n_val

    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            f'Split produced empty subset: train={n_train}, val={n_val}, test={n_test}. '
            f'Adjust ratios or use explicit directories.'
        )

    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    return train_idx, val_idx, test_idx


def build_datasets(args: argparse.Namespace) -> Tuple[Dataset, Dataset, Dataset, Dict[int, int]]:
    """Build train/val/test datasets from explicit dirs or one auto-split dir."""
    common_kwargs = dict(
        max_files=args.max_files,
        seq_stride=args.seq_stride,
        max_seq_len=args.max_seq_len,
        file_pattern=args.file_pattern,
        verbose=args.verbose,
    )

    if args.train_dir:
        if not args.val_dir or not args.test_dir:
            raise ValueError('When --train-dir is set, --val-dir and --test-dir are also required.')
        train_dataset = DCSequenceDataset(args.train_dir, **common_kwargs)
        val_dataset = DCSequenceDataset(args.val_dir, state_map=train_dataset.state_map, **common_kwargs)
        test_dataset = DCSequenceDataset(args.test_dir, state_map=train_dataset.state_map, **common_kwargs)
        return train_dataset, val_dataset, test_dataset, train_dataset.state_map

    if not args.data_dir:
        raise ValueError('Provide either --data-dir (auto split) or explicit --train-dir/--val-dir/--test-dir.')

    full_dataset = DCSequenceDataset(args.data_dir, **common_kwargs)
    train_idx, val_idx, test_idx = split_indices(
        len(full_dataset),
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.split_seed,
    )
    train_dataset = Subset(full_dataset, train_idx.tolist())
    val_dataset = Subset(full_dataset, val_idx.tolist())
    test_dataset = Subset(full_dataset, test_idx.tolist())

    print(
        f'[split] total={len(full_dataset)}, train={len(train_dataset)}, '
        f'val={len(val_dataset)}, test={len(test_dataset)}'
    )
    return train_dataset, val_dataset, test_dataset, full_dataset.state_map


def run_epoch(
    model: AJ_MIMO,
    dataset: Dataset,
    seq_lengths: Sequence[int],
    device: torch.device,
    args: argparse.Namespace,
    mse_loss: nn.Module,
    ce_loss: nn.Module,
    tau_nll: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scaler: Optional[GradScaler] = None,
    epoch: Optional[int] = None,
    phase: str = 'train',
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, float]:
    """Run one full epoch on a dataset for train or eval."""
    training = optimizer is not None
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_recon = 0.0
    total_trans = 0.0
    total_tau = 0.0
    seq_count = 0

    total_sq_err = 0.0
    total_abs_err = 0.0
    total_points = 0

    trans_correct = 0
    trans_total = 0

    log_every = max(1, args.log_every)
    use_amp = bool(args.amp and device.type == 'cuda')

    log_fn = log_fn or (lambda msg: print(msg, flush=True))

    seed_offset = 0 if training else 1000003
    epoch_seed = int(args.split_seed + seed_offset + (epoch or 0) * 7919)
    batches = build_length_bucketed_batches(
        num_items=len(dataset),
        batch_size=args.batch_size,
        lengths=seq_lengths,
        shuffle=training,
        bucket_size_multiplier=args.bucket_size_multiplier,
        seed=epoch_seed,
    )

    processed_sequences = 0
    next_log_at = log_every
    dataset_size = len(dataset)

    for batch_indices in batches:
        samples = [dataset[i] for i in batch_indices]
        x, y, dt, states, lengths = collate_padded_batch(samples)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        dt = dt.to(device, non_blocking=True)
        states = states.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)

        history_len = min(args.history_len, int(lengths.min().item()) - 1)
        if history_len < 1:
            continue

        pre_x = x[:, :history_len, :]
        pre_y = y[:, :history_len, :]
        pre_dt = dt[:, :history_len, :]
        pre_states = states[:, :history_len, :]

        with torch.no_grad():
            posterior = model.forward_posterior(
                in_x=pre_x,
                inputs=torch.cat([pre_x, pre_y], dim=-1),
                aj_states=pre_states,
                dt=pre_dt,
            )
        state0 = posterior['states'][:, -1].detach()

        fut_x = x[:, history_len:, :]
        fut_y = y[:, history_len:, :]
        fut_dt = dt[:, history_len:, :]
        fut_states = states[:, history_len:, :]
        fut_lengths = lengths - history_len

        max_fut_len = fut_x.shape[1]
        time_index = torch.arange(max_fut_len, device=device).unsqueeze(0)
        fut_mask = time_index < fut_lengths.unsqueeze(1)
        if not bool(fut_mask.any().item()):
            continue

        grad_context = contextlib.nullcontext() if training else torch.no_grad()
        with grad_context:
            with autocast(enabled=use_amp):
                pred = model.forward_prediction(
                    inputs=fut_x,
                    state0=state0,
                    aj_states=fut_states,
                    dt=fut_dt,
                )
                y_pred = pred['y']
                trans_logits = pred.get('trans_logits', None)
                trans_probs = pred['trans_probs']
                tau_params = pred['tau_params']

                diff = y_pred - fut_y
                point_mask = fut_mask.unsqueeze(-1).expand_as(diff)
                loss_recon = (diff.square()[point_mask]).mean()

                trans_labels, dwell_times = construct_transition_and_dwell_labels_batch(
                    fut_states,
                    fut_dt,
                    fut_lengths,
                    ignore_index=args.ignore_index,
                )
                valid_trans_mask = trans_labels != args.ignore_index

                if bool(valid_trans_mask.any().item()):
                    trans_pred_prob = trans_probs[valid_trans_mask]
                    trans_gt = trans_labels[valid_trans_mask]
                    tau_pred = tau_params[valid_trans_mask]
                    tau_gt = dwell_times[valid_trans_mask]

                    if trans_logits is not None:
                        trans_pred_logits = trans_logits[valid_trans_mask]
                        loss_trans = ce_loss(trans_pred_logits, trans_gt)
                        trans_hat = trans_pred_logits.argmax(dim=-1)
                    else:
                        # Backward compatibility for old checkpoints/models that
                        # only expose probabilities from the transition head.
                        safe_prob = trans_pred_prob.clamp_min(1e-8)
                        loss_trans = F.nll_loss(torch.log(safe_prob), trans_gt)
                        trans_hat = safe_prob.argmax(dim=-1)

                    loss_tau = tau_nll(tau_pred, tau_gt)
                    trans_correct += int((trans_hat == trans_gt).sum().item())
                    trans_total += int(trans_gt.numel())
                else:
                    loss_trans = torch.tensor(0.0, device=device)
                    loss_tau = torch.tensor(0.0, device=device)

                loss = args.gamma1 * loss_recon + args.gamma2 * (loss_trans + loss_tau)

        if training:
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        batch_seq_count = int(lengths.shape[0])
        diff_sq = diff.square()[point_mask]
        diff_abs = diff.abs()[point_mask]
        total_sq_err += float(diff_sq.sum().item())
        total_abs_err += float(diff_abs.sum().item())
        total_points += int(point_mask.sum().item())

        total_loss += float(loss.item()) * batch_seq_count
        total_recon += float(loss_recon.item()) * batch_seq_count
        total_trans += float(loss_trans.item()) * batch_seq_count
        total_tau += float(loss_tau.item()) * batch_seq_count
        seq_count += batch_seq_count

        processed_sequences += batch_seq_count
        if training and args.log_every > 0:
            while processed_sequences >= next_log_at or processed_sequences >= dataset_size:
                prefix = f'Epoch {epoch}/{args.epochs}' if epoch is not None else 'Epoch'
                log_fn(
                    f'{prefix} [{phase}] sequence {min(processed_sequences, dataset_size)}/{dataset_size} '
                    f'loss={loss.item():.4f}'
                )
                if processed_sequences >= dataset_size:
                    break
                next_log_at += log_every

    if seq_count == 0:
        raise RuntimeError(f'No valid sequences processed in phase={phase}')

    metrics = {
        'loss': total_loss / seq_count,
        'recon': total_recon / seq_count,
        'trans': total_trans / seq_count,
        'tau': total_tau / seq_count,
        'rmse': float(np.sqrt(total_sq_err / max(1, total_points))),
        'mae': total_abs_err / max(1, total_points),
        'trans_acc': trans_correct / max(1, trans_total),
        'trans_count': float(trans_total),
        'num_sequences': float(seq_count),
    }
    return metrics


def format_metrics(tag: str, m: Dict[str, float]) -> str:
    """Format metric dictionary for compact logging."""
    return (
        f'{tag}: loss={m["loss"]:.4f} recon={m["recon"]:.4f} '
        f'trans={m["trans"]:.4f} tau={m["tau"]:.4f} '
        f'rmse={m["rmse"]:.4f} mae={m["mae"]:.4f} '
        f'trans_acc={m["trans_acc"]:.4f} trans_n={int(m["trans_count"])}'
    )


class TrainLogger:
    """Lightweight logger that writes both stdout and a log file."""

    def __init__(self, log_path: str, append: bool = False):
        self.log_path = log_path
        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        if not append:
            with open(self.log_path, 'w', encoding='utf-8') as f:
                f.write('# train_with_prob_heads log\n')

    def __call__(self, message: str) -> None:
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{timestamp}] {message}'
        print(line, flush=True)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    ensure_parent_dir(path)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=True) + '\n')


def save_results_snapshot(
    results_path: str,
    best_epoch: int,
    best_val_loss: float,
    history: list,
    elapsed_seconds: float,
    last_epoch: int,
    status: str,
    test_metrics: Optional[Dict[str, float]] = None,
) -> None:
    ensure_parent_dir(results_path)
    payload = {
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'last_epoch': last_epoch,
        'status': status,
        'history': history,
        'elapsed_seconds': elapsed_seconds,
    }
    if test_metrics is not None:
        payload['test'] = test_metrics
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)


def train(args: argparse.Namespace) -> None:
    """Main training + validation + testing flow."""
    has_torchdiffeq = maybe_import_torchdiffeq()
    train_dataset, val_dataset, test_dataset, state_map = build_datasets(args)

    y_mean, y_std = compute_global_y_stats(train_dataset)
    sample_x, sample_y, _, _ = train_dataset[0]
    k_in = sample_x.shape[-1]
    k_out = sample_y.shape[-1]
    num_states = len(state_map)

    model = build_model(
        num_states=num_states,
        k_in=k_in,
        k_out=k_out,
        y_mean=y_mean,
        y_std=y_std,
        k_h=args.k_h,
        state_emb_dim=args.state_emb_dim,
        ode_scheme=args.ode_scheme,
    )

    cuda_available = torch.cuda.is_available()
    device = torch.device('cuda' if args.cuda and cuda_available else 'cpu')
    model.to(device)

    trans_counts, trans_event_n = collect_transition_counts(train_dataset, num_states)
    majority_acc = (
        float(trans_counts.max(dim=1).values.sum().item() / max(1.0, trans_counts.sum().item()))
        if trans_event_n > 0
        else 0.0
    )
    prior_applied = False
    if not args.disable_trans_prior_init:
        trans_log_prior = estimate_transition_log_prior(trans_counts, alpha=args.trans_prior_alpha)
        prior_applied = initialize_transition_prior_logits(model, trans_log_prior)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    mse_loss = nn.MSELoss()
    ce_loss = nn.CrossEntropyLoss(ignore_index=args.ignore_index)
    tau_nll = MixtureLogNormalNLL()
    scaler = GradScaler(enabled=bool(args.amp and device.type == 'cuda'))

    train_lengths = get_sequence_lengths(train_dataset)
    val_lengths = get_sequence_lengths(val_dataset)
    test_lengths = get_sequence_lengths(test_dataset)

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.save_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args.save_dir, 'best_model.pt')
    latest_ckpt_path = os.path.join(args.save_dir, 'last_checkpoint.pt')
    epoch_metrics_path = os.path.join(args.save_dir, args.epoch_metrics_file)
    log_path = os.path.join(args.save_dir, args.log_file)
    results_path = os.path.join(args.save_dir, 'metrics.json') if args.results_file == '' else args.results_file

    resume_path = args.resume_from if args.resume_from else latest_ckpt_path
    should_resume = bool(args.resume or args.resume_from)
    logger = TrainLogger(log_path, append=should_resume)
    if not should_resume and os.path.exists(epoch_metrics_path):
        os.remove(epoch_metrics_path)

    history = []
    best_val_loss = float('inf')
    best_epoch = -1
    start_epoch = 1
    last_epoch = 0

    start_time = time.time()
    if should_resume:
        if os.path.exists(resume_path):
            checkpoint = torch.load(resume_path, map_location=device)
            model.load_state_dict(checkpoint['model_state'])
            if 'optimizer_state' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state'])
            history = checkpoint.get('history', history)
            best_val_loss = float(checkpoint.get('best_val_loss', checkpoint.get('val_loss', best_val_loss)))
            best_epoch = int(checkpoint.get('best_epoch', checkpoint.get('epoch', best_epoch)))
            start_epoch = int(checkpoint.get('epoch', 0)) + 1
            last_epoch = start_epoch - 1
            logger(f'[resume] loaded checkpoint: {resume_path} (resume epoch={start_epoch})')
        else:
            logger(f'[resume] checkpoint not found: {resume_path}; training from scratch.')

    logger(f'[runtime] torchdiffeq_available={has_torchdiffeq}')
    logger(f'[runtime] device={device} (cuda_available={cuda_available}, requested_cuda={args.cuda})')
    logger(f'[runtime] ode_scheme={args.ode_scheme}, states={num_states}, train/val/test={len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}')
    logger(f'[runtime] batch_size={args.batch_size}, bucket_size_multiplier={args.bucket_size_multiplier}, amp={bool(args.amp and device.type == "cuda")}')
    logger(
        f'[runtime] transition_events_train={trans_event_n}, '
        f'trans_majority_acc_train={majority_acc:.4f}, '
        f'trans_prior_init={prior_applied}, alpha={args.trans_prior_alpha:.4f}'
    )
    logger(f'[runtime] save_dir={args.save_dir}')

    interrupted = False
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            train_metrics = run_epoch(
                model=model,
                dataset=train_dataset,
                seq_lengths=train_lengths,
                device=device,
                args=args,
                mse_loss=mse_loss,
                ce_loss=ce_loss,
                tau_nll=tau_nll,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                phase='train',
                log_fn=logger,
            )
            val_metrics = run_epoch(
                model=model,
                dataset=val_dataset,
                seq_lengths=val_lengths,
                device=device,
                args=args,
                mse_loss=mse_loss,
                ce_loss=ce_loss,
                tau_nll=tau_nll,
                optimizer=None,
                epoch=epoch,
                phase='val',
                log_fn=logger,
            )

            is_best = val_metrics['loss'] < best_val_loss
            if is_best:
                best_val_loss = val_metrics['loss']
                best_epoch = epoch

            epoch_record = {
                'epoch': epoch,
                'train': train_metrics,
                'val': val_metrics,
                'is_best': is_best,
                'best_epoch_so_far': best_epoch,
                'best_val_loss_so_far': best_val_loss,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            }
            history.append(epoch_record)
            append_jsonl(epoch_metrics_path, epoch_record)

            logger(f'Epoch {epoch}/{args.epochs} | {format_metrics("train", train_metrics)} | {format_metrics("val", val_metrics)}')

            checkpoint_payload = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
                'best_epoch': best_epoch,
                'state_map': state_map,
                'history': history,
                'args': vars(args),
            }
            torch.save(checkpoint_payload, latest_ckpt_path)
            if epoch % max(1, args.save_every) == 0:
                epoch_ckpt_path = os.path.join(ckpt_dir, f'epoch_{epoch:04d}.pt')
                torch.save(checkpoint_payload, epoch_ckpt_path)

            if is_best:
                torch.save(checkpoint_payload, best_ckpt_path)
                best_epoch_ckpt_path = os.path.join(ckpt_dir, f'best_epoch_{epoch:04d}.pt')
                torch.save(checkpoint_payload, best_epoch_ckpt_path)

            last_epoch = epoch
            save_results_snapshot(
                results_path=results_path,
                best_epoch=best_epoch,
                best_val_loss=best_val_loss,
                history=history,
                elapsed_seconds=time.time() - start_time,
                last_epoch=last_epoch,
                status='running',
                test_metrics=None,
            )
    except KeyboardInterrupt:
        interrupted = True
        logger('[signal] KeyboardInterrupt captured; checkpoints and logs have been saved.')

    if os.path.exists(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state'])

    test_metrics: Optional[Dict[str, float]] = None
    if not interrupted:
        test_metrics = run_epoch(
            model=model,
            dataset=test_dataset,
            seq_lengths=test_lengths,
            device=device,
            args=args,
            mse_loss=mse_loss,
            ce_loss=ce_loss,
            tau_nll=tau_nll,
            optimizer=None,
            phase='test',
            log_fn=logger,
        )

    elapsed = time.time() - start_time
    status = 'interrupted' if interrupted else 'finished'
    save_results_snapshot(
        results_path=results_path,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        history=history,
        elapsed_seconds=elapsed,
        last_epoch=last_epoch,
        status=status,
        test_metrics=test_metrics,
    )

    logger('=== Final Summary ===')
    logger(f'status={status}, best_val_epoch={best_epoch}, best_val_loss={best_val_loss:.4f}, elapsed={elapsed:.1f}s')
    if test_metrics is not None:
        logger(format_metrics('test', test_metrics))
    logger(f'[saved] metrics snapshot -> {results_path}')
    logger(f'[saved] best model -> {best_ckpt_path}')
    logger(f'[saved] latest checkpoint -> {latest_ckpt_path}')
    logger(f'[saved] epoch metrics -> {epoch_metrics_path}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train AJ-MIMO with probability heads')

    # data source: explicit splits or auto split from one directory
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Directory containing all CSV files (auto split mode)')
    parser.add_argument('--train-dir', type=str, default=None,
                        help='Directory containing train CSV files (explicit split mode)')
    parser.add_argument('--val-dir', type=str, default=None,
                        help='Directory containing validation CSV files (explicit split mode)')
    parser.add_argument('--test-dir', type=str, default=None,
                        help='Directory containing test CSV files (explicit split mode)')

    # auto split ratios
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Train split ratio in auto split mode')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Val split ratio in auto split mode')
    parser.add_argument('--test-ratio', type=float, default=0.15, help='Test split ratio in auto split mode')
    parser.add_argument('--split-seed', type=int, default=42, help='Random seed for auto split')

    # data preprocessing
    parser.add_argument('--file-pattern', type=str, default='*.csv', help='File pattern to scan in data dirs')
    parser.add_argument('--max-files', type=int, default=0, help='Use only first N files from each dir (0=all)')
    parser.add_argument('--seq-stride', type=int, default=1, help='Downsample sequence by taking every N-th step')
    parser.add_argument('--max-seq-len', type=int, default=0, help='Truncate each sequence to at most N steps (0=no truncation)')

    # training
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--k-h', dest='k_h', type=int, default=10, help='Hidden dimension')
    parser.add_argument('--state-emb-dim', type=int, default=8, help='State embedding dimension')
    parser.add_argument('--ode-scheme', type=str, default='euler', help='ODE solver scheme (euler/rk4/...)')
    parser.add_argument('--history-len', type=int, default=5, help='History steps for posterior init')
    parser.add_argument('--batch-size', type=int, default=8, help='Number of sequences per mini-batch')
    parser.add_argument('--bucket-size-multiplier', type=int, default=20,
                        help='Length-bucketing pool size multiplier (pool=batch_size*multiplier)')
    parser.add_argument('--gamma1', type=float, default=1.0, help='Weight for reconstruction loss')
    parser.add_argument('--gamma2', type=float, default=1.0, help='Weight for transition+dwell losses')
    parser.add_argument('--ignore-index', type=int, default=-100, help='Ignore label for CE loss')
    parser.add_argument('--disable-trans-prior-init', action='store_true',
                        help='Disable Markov-style transition log-prior initialization')
    parser.add_argument('--trans-prior-alpha', type=float, default=1.0,
                        help='Laplace smoothing alpha for transition prior initialization')

    # runtime and logging
    parser.add_argument('--cuda', action='store_true', help='Use CUDA if available')
    parser.add_argument('--amp', action='store_true', help='Enable CUDA AMP mixed precision')
    parser.add_argument('--log-every', type=int, default=1,
                        help='Print per-sequence progress every N steps in train phase (0=off)')
    parser.add_argument('--verbose', action='store_true', help='Verbose dataset logs')
    parser.add_argument('--log-file', type=str, default='train.log',
                        help='Training log filename under save-dir')
    parser.add_argument('--epoch-metrics-file', type=str, default='epoch_metrics.jsonl',
                        help='Per-epoch metrics JSONL filename under save-dir')
    parser.add_argument('--save-every', type=int, default=1,
                        help='Save one epoch checkpoint every N epochs (default: 1)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from save-dir/last_checkpoint.pt if it exists')
    parser.add_argument('--resume-from', type=str, default='',
                        help='Optional checkpoint path to resume from (overrides --resume default path)')

    # outputs
    parser.add_argument('--save-dir', type=str, default='./runs/prob_heads', help='Directory for model and metrics')
    parser.add_argument('--results-file', type=str, default='', help='Optional custom JSON result path')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
