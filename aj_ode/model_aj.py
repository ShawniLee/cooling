#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified AJ-MIMO model to work with the modified ``AJ_ODENets``.

This implementation provides the minimal functionality required by the testing
and training scripts.  It omits many advanced features of the original
implementation (e.g. state transformation rules, continuous-time encodings) and
instead focuses on integrating the probability heads and providing a clean
dictionary output from ``forward_posterior`` and ``forward_prediction``.

The key differences from the original version are:

* ``model_call`` returns a dictionary with keys ``'y'``, ``'states'``,
  ``'trans_probs'`` and ``'tau_params'``.
* The probability buffers in the underlying ``AJ_ODENets`` instance are reset
  at the start of each call.
* Only the ``merge`` cell type is supported (one cell per state with a GRU
  update).  Other cell types from the original implementation are omitted.

For full functionality, please refer to the original repository and apply
probability head integration as outlined in the accompanying report.
"""
from typing import Optional, Tuple

import torch
from torch import nn

from .odes_stationary import AJ_ODENets


class MSELoss_nan(nn.Module):
    """Mean squared error loss that ignores NaN targets."""

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mask = ~torch.isnan(target)
        diff = input[mask] - target[mask]
        return (diff ** 2).mean()


class AJ_MIMO(nn.Module):
    """Multivariate time-series model with ODE-based hidden dynamics and probability heads."""

    def __init__(self, ode_nums: int, layers: int, k_in: int, k_out: int, k_h: int,
                 y_mean, y_std, odes_para,
                 ode_2order: bool = False,
                 transformations=None,
                 state_transformation_predictor=None,
                 Ly_share: bool = False,
                 scheme: Optional[str] = None,
                 dropout: float = 0.0,
                 cell_type: str = 'merge') -> None:
        super().__init__()
        self.k_in = k_in
        self.k_out = k_out
        self.k_h = k_h
        self.dropout = dropout
        # loss criterion for reconstruction
        self.criterion = MSELoss_nan()
        # simple input expansion layers
        self.expand_input = nn.Sequential(
            nn.Linear(k_in, k_h),
            nn.Tanh()
        )
        self.expand_input_out = nn.Sequential(
            nn.Linear(k_in + k_out, k_h),
            nn.Tanh()
        )
        # instantiate forward and posterior ODE networks
        self.aj_odes_forward = AJ_ODENets(
            ode_nums=ode_nums,
            k_in=k_in,
            k_out=k_out,
            k_h=k_h,
            y_mean=torch.tensor(y_mean, dtype=torch.float32),
            y_std=torch.tensor(y_std, dtype=torch.float32),
            embed_dim=odes_para[0].get('state_emb_dim', 8) if isinstance(odes_para, list) else 8
        )
        self.aj_odes_posterior = AJ_ODENets(
            ode_nums=ode_nums,
            k_in=k_in,
            k_out=k_out,
            k_h=k_h,
            y_mean=torch.tensor(y_mean, dtype=torch.float32),
            y_std=torch.tensor(y_std, dtype=torch.float32),
            embed_dim=odes_para[0].get('state_emb_dim', 8) if isinstance(odes_para, list) else 8
        )

    def forward_posterior(self, in_x: torch.Tensor, inputs: torch.Tensor,
                          state0: Optional[torch.Tensor] = None,
                          aj_states: Optional[torch.Tensor] = None,
                          dt: Optional[torch.Tensor] = None,
                          **kwargs) -> dict:
        return self.model_call(
            model=self.aj_odes_posterior,
            expand_cell=self.expand_input_out,
            in_x=in_x,
            inputs=inputs,
            state0=state0,
            aj_states=aj_states,
            dt=dt
        )

    def forward_prediction(self, inputs: torch.Tensor,
                            state0: Optional[torch.Tensor] = None,
                            aj_states: Optional[torch.Tensor] = None,
                            dt: Optional[torch.Tensor] = None,
                            **kwargs) -> dict:
        return self.model_call(
            model=self.aj_odes_forward,
            expand_cell=self.expand_input,
            in_x=inputs,
            inputs=inputs,
            state0=state0,
            aj_states=aj_states,
            dt=dt
        )

    def model_call(self, model: AJ_ODENets, expand_cell: nn.Module,
                   in_x: torch.Tensor, inputs: torch.Tensor,
                   state0: Optional[torch.Tensor],
                   aj_states: Optional[torch.Tensor],
                   dt: Optional[torch.Tensor]) -> dict:
        """Core routine for posterior and forward passes.

        Parameters
        ----------
        model : AJ_ODENets
            The underlying ODE network (forward or posterior).
        expand_cell : nn.Module
            Network mapping input to hidden dimension (k_h).
        in_x : (bs, L, k_in) tensor
            Original input sequence.
        inputs : (bs, L, k_in) tensor
            Input sequence to be expanded and concatenated with in_x.
        state0 : (bs, k_h + k_out + 2) tensor, optional
            Initial state for the ODE network.  If ``None``, zeros are used.
        aj_states : (bs, L, 1) tensor, optional
            Discrete state indices provided for each time step.  These are
            passed to the ODE network to override internal state transitions.
        dt : (bs, L, 1) tensor, optional
            Time deltas for each time step.  If ``None``, default unit time is
            used.

        Returns
        -------
        A dictionary containing:
            - ``'y'``: (bs, L, k_out) tensor of model outputs.
            - ``'states'``: (bs, L, k_h + k_out + 2) tensor of states.
            - ``'trans_probs'``: (bs, L, ode_nums) tensor of transition probs,
                                 NaN where no transition occurred.
            - ``'tau_params'``: (bs, L, 2) tensor of Weibull parameters,
                                NaN where no transition occurred.
        """
        state = state0
        outputs: List[torch.Tensor] = []
        states: List[torch.Tensor] = []
        # reset probability buffers in underlying model
        model.reset_prob_buffers()
        # expand input and concatenate with original in_x
        expanded = expand_cell(inputs)
        inputs_cat = torch.cat([in_x, expanded], dim=-1)  # (bs, L, k_in + k_h)
        # default dt if not provided: unit time
        if dt is None:
            dt = torch.ones(inputs_cat.size(0), inputs_cat.size(1), 1,
                            device=inputs_cat.device)
        # iterate over sequence
        seq_len = inputs_cat.size(1)
        for i in range(seq_len):
            x0 = inputs_cat[:, i, :]  # (bs, k_in + k_h)
            dt_i = dt[:, i, :]       # (bs, 1)
            aj_state_i = aj_states[:, i, :] if aj_states is not None else None
            output, state = model(state, x0, dt=dt_i, new_s=aj_state_i)
            outputs.append(output)
            states.append(state)
        # stack results
        outputs = torch.stack(outputs, dim=1)  # (bs, L, k_out)
        states = torch.stack(states, dim=1)    # (bs, L, k_h + k_out + 2)
        trans_probs = torch.stack(model.trans_probs_list, dim=1)  # (bs, L, ode_nums)
        tau_params = torch.stack(model.tau_params_list, dim=1)    # (bs, L, 2)
        return {
            'y': outputs,
            'states': states,
            'trans_probs': trans_probs,
            'tau_params': tau_params
        }

    # Additional helper functions from the original implementation are omitted
    # because they are not required by the testing and training scripts.