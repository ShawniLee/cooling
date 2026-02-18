#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_with_prob_heads.py
=========================

This script provides an end-to-end training loop for the modified AJ-MIMO
model that incorporates two probability heads: a transition head (categorical
distribution over the next discrete state) and a dwell-time head (Weibull
distribution over the time spent in the current state).  The loss function
combines the original reconstruction loss (MSE on the continuous outputs)
with cross-entropy on the transition probabilities and negative log-likelihood
on the dwell-time distribution.

Dataset
-------
The training data is expected to come from the ``Generation A/DC`` folder of
the Hydraulic‑EoL‑Testing repository.  Each sample is a ``.zip`` archive
containing a CSV file with columns ``t``, ``Sensor 1`` … ``Sensor 9`` and
``State``.  ``Sensor 1`` is treated as the target variable (continuous
output), while ``Sensor 2``–``Sensor 9`` are used as input features.  The
``State`` column provides discrete operating states which are mapped to
contiguous integer indices starting at 0.

Usage
-----
Prepare a directory containing the DC sample zip files.  Then run:

::

   python3 train_with_prob_heads.py --data-dir /path/to/DC --epochs 10 --batch-size 1

By default the script trains on CPU; add ``--cuda`` to enable GPU training
if a CUDA device is available.  Other hyperparameters such as learning rate
and weighting coefficients can be adjusted via command-line options.

Dependencies
------------
* PyTorch (CPU or GPU)
* pandas and numpy for data loading
* The ``aj_ode`` package (already included in the cooling-master folder).  To
  import it, the script appends ``cooling-master`` to ``sys.path``.
* If ``torchdiffeq`` is not available, the script falls back to a simple
  Euler integrator provided in ``test_new_dataset.py``.  For realistic
  training, installing ``torchdiffeq`` is recommended.

Note
----
This script demonstrates one way to train the extended AJ-MIMO model with
probability heads.  It uses a per-sequence training scheme (batch size 1 by
default) and constructs transition and dwell-time labels on-the-fly from
discrete state sequences.  Feel free to adapt the loading and batching
strategy to your own experimental setup.

"""
import argparse
import glob
import os
import zipfile
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader

# -----------------------------------------------------------------------------
# Append the cooling-master directory to sys.path so we can import aj_ode
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
COOLING_MASTER_DIR = os.path.join(CURRENT_DIR, 'cooling-master')
import sys
if COOLING_MASTER_DIR not in sys.path:
    sys.path.append(COOLING_MASTER_DIR)

from aj_ode.model_aj import AJ_MIMO


def maybe_import_torchdiffeq() -> None:
    """
    Attempt to import torchdiffeq.  If not available, register a simple Euler
    integrator stub so that AJ_ODENets can call ``odeint``.  Without this,
    model instantiation would raise an ImportError.  See test_new_dataset.py
    for a similar implementation.
    """
    try:
        import torchdiffeq  # noqa: F401
    except ImportError:
        import types

        def _simple_odeint(func, y0, t, rtol=None, atol=None, method=None):
            # perform one Euler step between t[0] and t[-1]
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


class DCSequenceDataset(Dataset):
    """Dataset for the Hydraulic DC samples.

    Each item corresponds to one sequence extracted from a zip file.  The
    sequence contains input features (Sensor 2..9), target output (Sensor 1),
    time deltas ``dt``, and discrete state indices.  States are mapped to
    contiguous indices across the entire dataset to ensure embeddings work.
    """

    def __init__(self, data_dir: str, sensor_start: int = 2, sensor_end: int = 9):
        super().__init__()
        self.data_dir = data_dir
        self.sensor_start = sensor_start
        self.sensor_end = sensor_end
        # find all zip files (recursively)
        self.zip_paths = sorted(
            glob.glob(os.path.join(self.data_dir, '**', '*.zip'), recursive=True)
        )
        if not self.zip_paths:
            raise RuntimeError(f'No zip files found in {self.data_dir}')
        # load all sequences and build global state mapping
        sequences = []
        unique_states = set()
        for zp in self.zip_paths:
            # derive CSV path with same basename as the zip
            base_name = os.path.splitext(os.path.basename(zp))[0]
            csv_path = os.path.join(os.path.dirname(zp), base_name + '.csv')
            # extract CSV if not already present
            if not os.path.exists(csv_path):
                # read the first CSV file inside the zip and write to csv_path
                with zipfile.ZipFile(zp, 'r') as zf:
                    csv_name = None
                    for name in zf.namelist():
                        if name.lower().endswith('.csv'):
                            csv_name = name
                            break
                    if csv_name is None:
                        raise RuntimeError(f'No CSV file found in {zp}')
                    with zf.open(csv_name) as src, open(csv_path, 'wb') as dst:
                        dst.write(src.read())
                print(f"[extract] {zp} -> {csv_path}")
            else:
                print(f"[skip] CSV exists: {csv_path}")
            # load the CSV file
            t, x, y, dt, states = self._load_csv(csv_path)
            sequences.append((t, x, y, dt, states))
            unique_states.update(states.tolist())
        # create contiguous mapping for states
        self.state_map = {s: i for i, s in enumerate(sorted(unique_states))}
        # remap states
        self.sequences = []
        for t, x, y, dt, states in sequences:
            remapped = np.array([self.state_map[s] for s in states], dtype=np.int64)
            self.sequences.append((t, x, y, dt, remapped))

    def _load_csv(self, csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load a CSV file and return time, features, targets, dt, and states.

        Parameters
        ----------
        csv_path : str
            Path to the extracted CSV file.

        Returns
        -------
        t : np.ndarray
            Time stamps as float array.
        x : np.ndarray
            Input features array of shape (L, k_in).
        y : np.ndarray
            Target variable array of shape (L, 1).
        dt : np.ndarray
            Time differences as float array.
        states : np.ndarray
            Raw state ids as int array.
        """
        df = pd.read_csv(csv_path)
        t = df['t'].astype(float).values
        dt = pd.Series(t).diff().fillna(pd.Series(t).diff().iloc[1]).values
        x_cols = [f'Sensor {i}' for i in range(self.sensor_start, self.sensor_end + 1)]
        x = df[x_cols].astype(float).values
        y = df[['Sensor 1']].astype(float).values
        states = df['State'].astype(int).values
        return t, x, y, dt, states

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a single sequence as tensors: (x, y, dt, states)."""
        t, x_np, y_np, dt_np, states_np = self.sequences[idx]
        # convert to tensors
        x = torch.tensor(x_np, dtype=torch.float32)
        y = torch.tensor(y_np, dtype=torch.float32)
        dt = torch.tensor(dt_np, dtype=torch.float32).unsqueeze(-1)
        states = torch.tensor(states_np, dtype=torch.long).unsqueeze(-1)
        return x, y, dt, states


def compute_global_y_stats(dataset: DCSequenceDataset) -> Tuple[np.ndarray, np.ndarray]:
    """Compute global mean and std of the target variable across the dataset.

    Each element of ``dataset.sequences`` is a 5-tuple ``(t, x, y, dt, states)``.
    We only need the ``y`` part (index 2) to compute statistics.  This function
    collects all y arrays and computes their mean and standard deviation.
    """
    ys = []
    for seq in dataset.sequences:
        # seq: (t, x, y, dt, states); extract y (index 2)
        ys.append(seq[2])
    all_y = np.concatenate(ys, axis=0)
    y_mean = all_y.mean(axis=0)
    y_std = all_y.std(axis=0) + 1e-6
    return y_mean, y_std


class WeibullNLL(nn.Module):
    """Negative log-likelihood of the Weibull distribution.

    Given parameters (kappa, lambda) and observed dwell times tau, computes
    -log(pdf) for the Weibull distribution.  Both parameters and tau must be
    positive.  A small epsilon is added to avoid log(0).
    """

    def forward(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        kappa = params[:, 0]
        lam = params[:, 1]
        eps = 1e-6
        log_pdf = (
            torch.log(kappa + eps)
            - torch.log(lam + eps)
            + (kappa - 1) * (torch.log(tau + eps) - torch.log(lam + eps))
            - ((tau + eps) / (lam + eps)) ** kappa
        )
        return -log_pdf.mean()


def build_model(num_states: int, k_in: int, k_out: int, y_mean: np.ndarray, y_std: np.ndarray,
                k_h: int = 20, state_emb_dim: int = 8) -> AJ_MIMO:
    """Construct the AJ_MIMO model with probability heads.

    Parameters
    ----------
    num_states : int
        Number of discrete ODE modes (unique state indices).
    k_in : int
        Number of input features (Sensor 2..9 -> 8).
    k_out : int
        Number of output variables (Sensor 1 -> 1).
    y_mean : array-like
        Mean of the output variable for normalization.
    y_std : array-like
        Standard deviation of the output variable.
    k_h : int, optional
        Dimension of hidden state and expanded input.  Should match
        ``AJ_ODENets.k_expand_in`` (default 20).
    state_emb_dim : int, optional
        Dimension of discrete state embeddings used by probability heads.
    """
    # build odes_para list: one entry per state
    odes_para = []
    for i in range(num_states):
        # assign 'gru' cell and direct output y_type
        odes_para.append({
            'name': f'state-{i}',
            'cell': 'gru',
            'y_type': ['d'],
            'state_emb_dim': state_emb_dim
        })
    # instantiate model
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
        scheme='rk4',
        dropout=0.0,
        cell_type='merge'
    )
    return model


def construct_transition_and_dwell_labels(states: torch.Tensor, dt: torch.Tensor,
                                          ignore_index: int = -100) -> Tuple[torch.Tensor, torch.Tensor]:
    """Given a sequence of discrete states and time deltas, construct labels for
    transitions and dwell times.

    Parameters
    ----------
    states : (L, 1) tensor of int64
        Discrete state indices for each time step.
    dt : (L, 1) tensor of floats
        Time delta between consecutive samples (seconds).
    ignore_index : int
        Label used for non-transition positions (ignored by CrossEntropyLoss).

    Returns
    -------
    transition_labels : (L,) tensor of int64
        For each time step ``i``, if ``states[i] != states[i-1]`` (i.e., a
        transition occurs), the label is the new state index ``states[i]``;
        otherwise ``ignore_index``.
    dwell_times : (L,) tensor of floats
        For each time step ``i`` where a transition occurs, the dwell time is
        the sum of ``dt`` values in the previous segment (i.e., until the
        current time step).  Non-transition positions are filled with zero.
    """
    L = states.shape[0]
    transition_labels = torch.full((L,), ignore_index, dtype=torch.long)
    dwell_times = torch.zeros((L,), dtype=dt.dtype)
    # start of current segment
    seg_start = 0
    for i in range(1, L):
        if states[i] != states[i - 1]:
            # a transition occurs at step i (state changes from states[i-1] to states[i])
            transition_labels[i] = states[i].item()
            # dwell time is the sum of dt from seg_start to i-1
            dwell_time = dt[seg_start:i].sum().item()
            dwell_times[i] = dwell_time
            seg_start = i  # new segment begins
    return transition_labels, dwell_times


def train(args: argparse.Namespace) -> None:
    """Main training loop."""
    maybe_import_torchdiffeq()
    # prepare dataset and dataloader
    dataset = DCSequenceDataset(args.data_dir)
    y_mean, y_std = compute_global_y_stats(dataset)
    num_states = len(dataset.state_map)
    k_in = dataset[0][0].shape[-1]
    k_out = dataset[0][1].shape[-1]
    # build model
    model = build_model(num_states, k_in, k_out, y_mean, y_std, k_h=args.k_h, state_emb_dim=args.state_emb_dim)
    device = torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')
    model.to(device)
    # optimizers and losses
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    mse_loss = nn.MSELoss()
    ce_loss = nn.CrossEntropyLoss(ignore_index=args.ignore_index)
    weibull_nll = WeibullNLL()
    # training loop
    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_trans = 0.0
        epoch_tau = 0.0
        total_steps = 0
        for seq_idx in range(len(dataset)):
            x, y, dt, states = dataset[seq_idx]
            # move to device and add batch dimension
            x = x.to(device).unsqueeze(0)
            y = y.to(device).unsqueeze(0)
            dt = dt.to(device).unsqueeze(0)
            states = states.to(device).unsqueeze(0)
            # split history and future; use history_length to initialize hidden state
            history_len = min(args.history_len, x.shape[1] // 2)
            pre_x = x[:, :history_len, :]
            pre_y = y[:, :history_len, :]
            pre_dt = dt[:, :history_len, :]
            pre_states = states[:, :history_len, :]
            # posterior run to get initial hidden state
            posterior = model.forward_posterior(
                in_x=pre_x,
                inputs=torch.cat([pre_x, pre_y], dim=-1),
                aj_states=pre_states,
                dt=pre_dt
            )
            state0 = posterior['states'][:, -1]
            # future sequence
            fut_x = x[:, history_len:, :]
            fut_y = y[:, history_len:, :]
            fut_dt = dt[:, history_len:, :]
            fut_states = states[:, history_len:, :]
            # forward prediction
            pred = model.forward_prediction(
                inputs=fut_x,
                state0=state0,
                aj_states=fut_states,
                dt=fut_dt
            )
            y_pred = pred['y']  # (1, L, k_out)
            trans_probs = pred['trans_probs']  # (1, L, num_states)
            tau_params = pred['tau_params']    # (1, L, 2)
            # compute reconstruction loss on y
            loss_recon = mse_loss(y_pred, fut_y)
            # construct labels for transitions and dwell times
            trans_labels, dwell_times = construct_transition_and_dwell_labels(
                fut_states.squeeze(0), fut_dt.squeeze(0), ignore_index=args.ignore_index
            )
            # flatten predictions and labels where transitions occur
            # valid_mask indicates positions where trans_labels != ignore_index
            valid_mask = trans_labels != args.ignore_index
            if valid_mask.sum() > 0:
                # select predictions at valid positions
                trans_pred = trans_probs.squeeze(0)[valid_mask]  # shape (N_trans, num_states)
                trans_gt = trans_labels[valid_mask].to(device)
                tau_pred = tau_params.squeeze(0)[valid_mask]      # shape (N_trans, 2)
                tau_gt = dwell_times[valid_mask].to(device)
                loss_trans = ce_loss(trans_pred, trans_gt)
                loss_tau = weibull_nll(tau_pred, tau_gt)
            else:
                # no transitions in this sequence; set losses to zero
                loss_trans = torch.tensor(0.0, device=device)
                loss_tau = torch.tensor(0.0, device=device)
            # total weighted loss
            loss = args.gamma1 * loss_recon + args.gamma2 * (loss_trans + loss_tau)
            # backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # accumulate statistics
            epoch_loss += loss.item()
            epoch_recon += loss_recon.item()
            epoch_trans += loss_trans.item()
            epoch_tau += loss_tau.item()
            total_steps += 1
        # epoch summary
        print(f'Epoch {epoch + 1}/{args.epochs} | '
              f'Loss: {epoch_loss/total_steps:.4f} | '
              f'Recon: {epoch_recon/total_steps:.4f} | '
              f'Trans: {epoch_trans/total_steps:.4f} | '
              f'Tau: {epoch_tau/total_steps:.4f}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train AJ-MIMO with probability heads')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to directory containing DC zip files')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size (unused in this implementation)')
    parser.add_argument('--k-h', dest='k_h', type=int, default=20,
                        help='Hidden dimension (should match AJ_ODENets.k_expand_in)')
    parser.add_argument('--state-emb-dim', type=int, default=8,
                        help='Dimension of discrete state embeddings')
    parser.add_argument('--gamma1', type=float, default=1.0,
                        help='Weight for reconstruction loss')
    parser.add_argument('--gamma2', type=float, default=1.0,
                        help='Weight for transition and dwell-time losses')
    parser.add_argument('--history-len', type=int, default=10,
                        help='Length of history used for posterior initialization')
    parser.add_argument('--ignore-index', type=int, default=-100,
                        help='Label to ignore in CrossEntropyLoss')
    parser.add_argument('--cuda', action='store_true', help='Use CUDA if available')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)