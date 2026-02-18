#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_new_dataset.py
====================

This script provides a simple sanity check for the modified AJ-MIMO model
with probability heads.  It loads a single DC sample ``.zip`` file from
the Hydraulic‑EoL‑Testing dataset, constructs the model, runs a posterior
initialization on a short history, performs forward prediction on the rest
of the sequence, and prints the shapes of the outputs and probability
head tensors.  Use this to verify that the model and data pipeline are
working as expected before running full training.

Usage:

```
python3 test_new_dataset.py --zip /path/to/Pump_A_DC35_0.zip
```

If ``torchdiffeq`` is not installed, the script will fall back to a
simple Euler integrator so that the model can run.  For best results,
install ``torchdiffeq``.
"""
import argparse
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import torch

def maybe_import_torchdiffeq() -> None:
    """
    Try to import torchdiffeq; if unavailable, register a simple Euler
    integrator as a stub.  This allows AJ_ODENets to call ``odeint``
    without raising ImportError.
    """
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
        sys.modules['torchdiffeq'] = torchdiffeq_stub


def append_cooling_path() -> None:
    """
    Append the ``cooling-master`` directory (sibling of this file) to ``sys.path``
    so that aj_ode modules can be imported.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    cooling_dir = os.path.join(current_dir, 'cooling-master')
    if cooling_dir not in sys.path:
        sys.path.append(cooling_dir)


def load_dc_sample(zip_path: str):
    """
    Load a DC sample zip file.  Returns time, features x, targets y, dt, and
    contiguous state indices.
    """
    with zipfile.ZipFile(zip_path, 'r') as zf:
        csv_name = None
        for name in zf.namelist():
            if name.lower().endswith('.csv'):
                csv_name = name
                break
        if csv_name is None:
            raise RuntimeError(f'No CSV found in {zip_path}')
        with zf.open(csv_name) as f:
            df = pd.read_csv(f)
    # time and dt
    t = df['t'].astype(float).values
    dt = pd.Series(t).diff().fillna(pd.Series(t).diff().iloc[1]).values
    # features: Sensors 2..9
    x = df[[f'Sensor {i}' for i in range(2, 10)]].astype(float).values
    # target: Sensor 1
    y = df[['Sensor 1']].astype(float).values
    # states: contiguous mapping
    raw_states = df['State'].astype(int).values
    uniq = sorted(set(raw_states))
    state_map = {s: i for i, s in enumerate(uniq)}
    states = np.array([state_map[s] for s in raw_states], dtype=np.int64)
    return t, x, y, dt, states


def test_model_on_dc(zip_path: str, history_len: int = 10) -> None:
    """
    Load a DC sample, build the AJ-MIMO model, run posterior and forward
    prediction, and print shapes of outputs and probability heads.
    """
    # prepare environment
    maybe_import_torchdiffeq()
    append_cooling_path()
    from aj_ode.model_aj import AJ_MIMO

    # load data
    t, x_np, y_np, dt_np, states_np = load_dc_sample(zip_path)
    # convert to tensors
    x = torch.tensor(x_np, dtype=torch.float32).unsqueeze(0)
    y = torch.tensor(y_np, dtype=torch.float32).unsqueeze(0)
    dt = torch.tensor(dt_np, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
    states = torch.tensor(states_np, dtype=torch.long).unsqueeze(0).unsqueeze(-1)
    # compute target stats
    y_mean = y_np.mean(axis=0)
    y_std = y_np.std(axis=0) + 1e-6
    # unique states
    uniq_states = sorted(set(states_np))
    ode_nums = len(uniq_states)
    k_in = x.shape[-1]
    k_out = y.shape[-1]
    k_h = 20  # match AJ_ODENets.k_expand_in
    # build model
    odes_para = []
    for idx in range(ode_nums):
        odes_para.append({
            'name': f'state-{idx}',
            'cell': 'gru',
            'y_type': ['d'],
            'state_emb_dim': 8
        })
    model = AJ_MIMO(
        ode_nums=ode_nums,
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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    x = x.to(device)
    y = y.to(device)
    dt = dt.to(device)
    states = states.to(device)
    # posterior initialization
    history_len = min(history_len, x.shape[1] // 2)
    pre_x = x[:, :history_len, :]
    pre_y = y[:, :history_len, :]
    pre_dt = dt[:, :history_len, :]
    pre_states = states[:, :history_len, :]
    posterior = model.forward_posterior(
        in_x=pre_x,
        inputs=torch.cat([pre_x, pre_y], dim=-1),
        aj_states=pre_states,
        dt=pre_dt
    )
    state0 = posterior['states'][:, -1]
    # forward prediction
    fut_x = x[:, history_len:, :]
    fut_dt = dt[:, history_len:, :]
    fut_states = states[:, history_len:, :]
    pred = model.forward_prediction(
        inputs=fut_x,
        state0=state0,
        aj_states=fut_states,
        dt=fut_dt
    )
    y_pred = pred['y']
    trans_probs = pred['trans_probs']
    tau_params = pred['tau_params']
    # print shapes
    print('y_pred shape:', y_pred.shape)
    if trans_probs is not None:
        print('trans_probs shape:', trans_probs.shape)
    if tau_params is not None:
        print('tau_params shape:', tau_params.shape)
    # print first few entries for sanity
    print('First 5 time steps trans_probs:')
    if trans_probs is not None:
        print(trans_probs[0, :5])
    print('First 5 time steps tau_params:')
    if tau_params is not None:
        print(tau_params[0, :5])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Test AJ-MIMO model on a single DC sample')
    parser.add_argument('--zip', type=str, required=True, help='Path to a DC sample zip file')
    parser.add_argument('--history-len', type=int, default=10, help='Length of history for posterior init')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    test_model_on_dc(args.zip, history_len=args.history_len)