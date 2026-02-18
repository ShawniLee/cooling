#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified implementation of AJ_ODENets with probability heads.

This module implements a minimal version of the original ``aj_ode/odes_stationary.py``
to support the testing and training scripts in this project.  It omits many
advanced features of the original code (e.g. continuous ODE solvers,
state transformation rules) and instead focuses on providing:

* A probabilistic head that predicts a distribution over the next discrete state
  and Weibull parameters for dwell time when a state transition occurs.
* A simple GRU-based cell that updates a hidden state and generates an output
  using a small MLP.  Each discrete state has its own cell.
* Basic time accumulation and reset logic for dwell time measurement.
* Buffers for probability head outputs that are collected at each time step.

The API is designed to be compatible with the modified ``AJ_MIMO`` class in
``model_aj.py``.  Users who have access to the full original implementation
should apply the probability head integration logic described in the report
instead of replacing their entire ``aj_ode`` folder with this simplified
version.
"""
from typing import List, Optional, Tuple

import torch
from torch import nn


class ProbabilityHeads(nn.Module):
    """Two probability heads for state transition and dwell-time prediction.

    Given a hidden representation ``Z_k`` (concatenation of hidden state and
    output) and a discrete state index ``s_k``, the transition head outputs
    a softmax distribution over the next state, while the dwell-time head
    outputs positive Weibull parameters (kappa, lambda) via softplus.
    """

    def __init__(self, hidden_dim: int, num_states: int, embed_dim: int = 8):
        super().__init__()
        self.state_emb = nn.Embedding(num_states, embed_dim)
        mid_dim = max(1, hidden_dim // 2)
        # Transition head: hidden_dim + embed_dim -> mid_dim -> num_states
        self.trans_head = nn.Sequential(
            nn.Linear(hidden_dim + embed_dim, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, num_states)
        )
        # Dwell-time head: hidden_dim + embed_dim -> mid_dim -> 2 (kappa, lambda)
        self.tau_head = nn.Sequential(
            nn.Linear(hidden_dim + embed_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, 2),
            nn.Softplus()
        )

    def forward(self, Z_k: torch.Tensor, s_k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.state_emb(s_k.squeeze(-1).long())
        features = torch.cat([Z_k, emb], dim=-1)
        logits = self.trans_head(features)
        trans_prob = torch.softmax(logits, dim=-1)
        tau_params = self.tau_head(features) + 1e-6
        return trans_prob, tau_params


class SimpleODECell(nn.Module):
    """A simple GRU-based ODE cell with an output decoder.

    The cell takes as input the concatenation of the expanded continuous input
    (hidden dimension) and the original continuous input, plus a single
    dimension for the cumulative dwell time passed through a sigmoid.  It
    updates the hidden state using a GRU cell and then produces an output via
    a small feedforward network.
    """

    def __init__(self, k_in: int, k_h: int, k_out: int):
        super().__init__()
        # The GRUCell expects input of size k_in + k_h + 1 (s_cum_t)
        self.gru = nn.GRUCell(k_in + k_h + 1, k_h)
        self.decoder = nn.Sequential(
            nn.Linear(k_h, k_h * 2),
            nn.Tanh(),
            nn.Linear(k_h * 2, k_out)
        )

    def forward(self, h: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """
        Update hidden state and output.

        Parameters
        ----------
        h : (bs, k_h) tensor
            Previous hidden state.
        x_t : (bs, k_in + k_h + 1) tensor
            Concatenation of s_cum_t (1,), original input features (k_in,) and
            expanded input features (k_h,).

        Returns
        -------
        new_ht : (bs, k_h + k_out) tensor
            Concatenation of updated hidden state and new output.
        """
        h_next = self.gru(x_t, h)
        y = self.decoder(h_next)
        return torch.cat([h_next, y], dim=-1)


class AJ_ODENets(nn.Module):
    """A simplified multi-ODE network with probability heads.

    Each discrete state is associated with its own ``SimpleODECell``.  The
    network maintains a hidden state, cumulative dwell time, and discrete state
    index for each sample in the batch.  On each forward step, it updates
    the hidden state and output, resets the dwell time on transitions, and
    optionally applies provided ``new_s`` indices instead of computing state
    transitions internally.  When transitions occur, it applies the probability
    heads to produce a transition distribution and dwell-time parameters.
    """

    def __init__(self, ode_nums: int, k_in: int, k_out: int, k_h: int,
                 y_mean: Optional[torch.Tensor] = None,
                 y_std: Optional[torch.Tensor] = None,
                 embed_dim: int = 8) -> None:
        super().__init__()
        self.k_in = k_in
        self.k_out = k_out
        self.k_h = k_h
        self.k_expand_in = k_h  # expanded input dimension equals hidden dim
        self.k_t = 1
        self.ode_nums = ode_nums
        # ODE cells for each discrete state
        self.odes = nn.ModuleList([
            SimpleODECell(k_in, k_h, k_out) for _ in range(ode_nums)
        ])
        # probability heads
        self.prob_heads = ProbabilityHeads(hidden_dim=k_h + k_out,
                                           num_states=ode_nums,
                                           embed_dim=embed_dim)
        self.trans_probs_list: List[torch.Tensor] = []
        self.tau_params_list: List[torch.Tensor] = []
        # store normalisation (not used in this simplified version)
        self.y_mean = None if y_mean is None else nn.Parameter(y_mean.clone(), requires_grad=False)
        self.y_std = None if y_std is None else nn.Parameter(y_std.clone(), requires_grad=False)

    def reset_prob_buffers(self) -> None:
        """Clear probability head output buffers."""
        self.trans_probs_list = []
        self.tau_params_list = []

    def forward(self, state: Optional[torch.Tensor], xt: torch.Tensor,
                dt: torch.Tensor, new_s: Optional[torch.Tensor] = None,
                **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward one time step.

        Parameters
        ----------
        state : (bs, k_h + k_out + 2) or None
            Concatenation of hidden state, output, cumulative dwell time and
            discrete state index.  If ``None``, a zero state is initialised.
        xt : (bs, k_in + k_h) tensor
            Concatenation of original input (k_in) and expanded input (k_h).
        dt : (bs, 1) tensor
            Time delta for this step.
        new_s : (bs, 1) tensor, optional
            Provided discrete state index for this step.  If ``None``, the
            previous state is kept (no transition computed internally).

        Returns
        -------
        output : (bs, k_out) tensor
            The predicted output at this time step.
        new_state : (bs, k_h + k_out + 2) tensor
            Updated concatenation of hidden state, output, cumulative dwell time
            and discrete state index.
        """
        bs = xt.size(0)
        # initialise state if necessary
        if state is None:
            # state: [hidden_and_output (k_h+k_out), cum_t (1), s (1)]
            state = torch.zeros(bs, self.k_h + self.k_out + 2, device=xt.device)
        ht = state[..., :self.k_h + self.k_out]  # (bs, k_h + k_out)
        cum_t = state[..., -2:-1]               # (bs, 1)
        s = state[..., -1:].long()              # (bs, 1)
        # split ht into h and y_prev (not used for update)
        h = ht[..., :self.k_h]  # (bs, k_h)
        # build input to ODE cell: [sigmoid(cum_t), original input (k_in), expanded input (k_h)]
        s_cum_t = torch.sigmoid(cum_t)
        x_t = torch.cat([s_cum_t, xt], dim=-1)
        # determine new_s: if provided, use it; else keep previous state
        if new_s is None:
            new_s = s
        # prepare containers for probability heads
        full_trans = torch.full((bs, self.ode_nums), float('nan'), device=xt.device)
        full_tau = torch.full((bs, 2), float('nan'), device=xt.device)
        # update hidden state and output per state
        new_ht = torch.zeros_like(ht)
        for i in range(self.ode_nums):
            mask = (s.squeeze(-1) == i)
            if mask.any():
                h_i = h[mask]
                xt_i = x_t[mask]
                updated = self.odes[i](h_i, xt_i)
                new_ht[mask] = updated
        # update cumulative dwell time
        new_cum_t = cum_t + dt
        # detect transitions
        updated_mask = (s.squeeze(-1) != new_s.squeeze(-1))
        # reset dwell time for transitions
        new_cum_t[updated_mask] = 0.0
        # compute probability head outputs for transitions
        if updated_mask.any():
            Z_k = new_ht[updated_mask]
            s_k = s[updated_mask]
            p_trans, p_tau = self.prob_heads(Z_k, s_k)
            full_trans[updated_mask] = p_trans
            full_tau[updated_mask] = p_tau
        # append probability outputs to buffers
        self.trans_probs_list.append(full_trans)
        self.tau_params_list.append(full_tau)
        # build new state
        new_state = torch.cat([new_ht, new_cum_t, new_s], dim=-1)
        # output is the last k_out dimensions of new_ht
        output = new_ht[..., self.k_h:]
        return output, new_state