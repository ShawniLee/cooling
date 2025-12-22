#!/usr/bin/python
# -*- coding:utf8 -*-

import torch

from common.modules import MSELoss_nan
from torch import nn
from aj_ode.odes_stationary import AJ_ODENets
from  aj_ode.interpolate import natural_cubic_spline_coeffs,NaturalCubicSpline

class AJ_MIMO(nn.Module):

    def __init__(self, ode_nums, layers, k_in, k_out, k_h, y_mean, y_std, odes_para,
                 ode_2order=False, transformations=None, state_transformation_predictor=None, Ly_share=False,scheme=None,
                 dropout=0., cell_type='merge'):
        # potential kwargs: meandt, train_scheme, eval_scheme

        super().__init__()
        self.k_in = k_in
        self.k_out = k_out
        self.k_h = k_h
        self.dropout = dropout
        self.criterion = MSELoss_nan()
        self.cell_type = cell_type
        self.use_learned_switch = False
        self.duration_gate_dt_scale = 1.0
        self.expand_input = nn.Sequential(nn.Linear(k_in, k_h), nn.Tanh())
        self.expand_input_out = nn.Sequential(nn.Linear(k_in + k_out, k_h), nn.Tanh())
        self.ode_nums = ode_nums
        self.aj_odes_forward = AJ_ODENets(ode_nums, layers, k_in, k_out, k_h, y_mean, y_std,
                                                  odes_para=odes_para, ode_2order=ode_2order,
                                                  state_transformation_predictor=state_transformation_predictor,
                                                  transformations_rules=transformations, cell_type=cell_type,
                                                  Ly_share=Ly_share,scheme=scheme)
        self.aj_odes_posterior = AJ_ODENets(ode_nums, layers, k_in, k_out, k_h, y_mean, y_std,
                                                   odes_para=odes_para, ode_2order=ode_2order,
                                                    cell_type=cell_type,
                                                    Ly_share=Ly_share,scheme=scheme)

        trans_in_dim = self._transition_in_dim(k_in=k_in, k_out=k_out, k_h=k_h, cell_type=cell_type)
        self.transition_head = nn.Sequential(
            nn.Linear(trans_in_dim, k_h),
            nn.Tanh(),
            nn.Linear(k_h, ode_nums),
        )
        self.transition_bias = nn.Parameter(torch.zeros(ode_nums, ode_nums))
        self.register_buffer('transition_mask', torch.ones(ode_nums, ode_nums, dtype=torch.bool))

        self.duration_head = nn.Sequential(
            nn.Linear(trans_in_dim, k_h),
            nn.Tanh(),
            nn.Linear(k_h, 1),
        )

    @staticmethod
    def _transition_in_dim(k_in: int, k_out: int, k_h: int, cell_type: str) -> int:
        xt_dim = (1 + k_in + k_h) if cell_type == 'merge' else (k_in + k_h)
        state_no_s_dim = (k_out + k_h + 1)  # [y,h,cum_t]
        return state_no_s_dim + xt_dim

    def init_transition_prior(self, prior_log_probs: torch.Tensor) -> None:
        """
        Initialize the per-previous-state transition bias with dataset-level transition log-probabilities.
        Expected shape: (ode_nums, ode_nums).
        """
        if prior_log_probs.shape != self.transition_bias.shape:
            raise ValueError(
                f"prior_log_probs must have shape {tuple(self.transition_bias.shape)}, got {tuple(prior_log_probs.shape)}"
            )
        self.transition_bias.data.copy_(prior_log_probs.to(self.transition_bias.device))

    def set_transition_mask(self, mask: torch.Tensor) -> None:
        """
        Set allowed transitions mask of shape (ode_nums, ode_nums).
        mask[i, j] == True means transition i->j is allowed.
        """
        if mask.shape != self.transition_mask.shape:
            raise ValueError(
                f"mask must have shape {tuple(self.transition_mask.shape)}, got {tuple(mask.shape)}"
            )
        self.transition_mask.data.copy_(mask.to(self.transition_mask.device).bool())

    def _build_xt_for_heads(self, x_in: torch.Tensor, cum_t_next: torch.Tensor) -> torch.Tensor:
        if self.cell_type == 'merge':
            s_cum_t = torch.sigmoid(cum_t_next)
            return torch.cat([s_cum_t, x_in, self.expand_input(x_in)], dim=-1)
        return torch.cat([x_in, self.expand_input(x_in)], dim=-1)

    def _learned_next_state(self, prev_state: torch.Tensor, x_in: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """
        Predict s_t from (prev_state, x_t, dt_t) using learned duration+transition heads.
        Returns shape (bs, 1) int tensor.
        """
        s_prev = prev_state[..., -1].long()
        cum_t_next = prev_state[..., -2:-1] + dt

        # state_for_heads = [y,h,cum_t_next,s_prev]
        state_for_heads = torch.cat([prev_state[..., :-2], cum_t_next, prev_state[..., -1:]], dim=-1)
        xt = self._build_xt_for_heads(x_in=x_in, cum_t_next=cum_t_next)
        trans_x = torch.cat([state_for_heads[..., :-1], xt], dim=-1)

        trans_logits = self.transition_head(trans_x) + self.transition_bias[s_prev]
        allowed = self.transition_mask[s_prev]
        trans_logits = trans_logits.masked_fill(~allowed, -1e9)
        pred_remaining_time = torch.nn.functional.softplus(self.duration_head(trans_x)).squeeze(dim=-1)

        gate_scale = float(self.duration_gate_dt_scale) if self.duration_gate_dt_scale is not None else 1.0
        switch_now = pred_remaining_time <= gate_scale * dt.squeeze(dim=-1)

        new_s = s_prev.clone()
        if torch.any(switch_now):
            new_s[switch_now] = trans_logits[switch_now].argmax(dim=-1)
        return new_s.unsqueeze(dim=-1)

    def states_classification(self, states, inputs,t):
        reshape = False
        bs, l = None, None
        if len(states.shape) == 3:
            reshape = True
            bs, l, _ = states.shape
            states = states.reshape(-1, states.shape[-1]).contiguous()
            inputs = inputs.reshape(-1, inputs.shape[-1]).contiguous()
            t = t.reshape(-1, t.shape[-1]).contiguous()
        if self.cell_type == 'merge':
            xt = torch.cat([t,inputs, self.expand_input(inputs)], dim=-1)
        else:
            xt = torch.cat([inputs, self.expand_input(inputs)], dim=-1)

        new_s, new_s_prob, extra_info = self.aj_odes_forward.state_transform(states, xt,x_in=inputs)
        # Transition logits: supervised during training (Step 1). Not used for switching yet.
        s_prev = states[..., -1].long()
        trans_x = torch.cat([states[..., :-1], xt], dim=-1)
        trans_logits = self.transition_head(trans_x) + self.transition_bias[s_prev]
        allowed = self.transition_mask[s_prev]
        trans_logits = trans_logits.masked_fill(~allowed, -1e9)
        extra_info['trans_logits'] = trans_logits
        extra_info['pred_remaining_time'] = torch.nn.functional.softplus(self.duration_head(trans_x))
        if reshape:
            new_s_prob = new_s_prob.reshape(bs, l, -1)
            new_s = new_s.reshape(bs, l, -1)
            extra_info['trans_logits'] = trans_logits.reshape(bs, l, -1)
            extra_info['pred_remaining_time'] = extra_info['pred_remaining_time'].reshape(bs, l, -1)
            if 'predicted_stop_cum_time' in extra_info.keys():
                extra_info['predicted_stop_cum_time'] = extra_info['predicted_stop_cum_time'].reshape(bs, l, -1)
                extra_info['real_cum_time'] = extra_info['real_cum_time'].reshape(bs, l, -1)

        return new_s, new_s_prob, extra_info

    def forward_posterior(self, in_x ,inputs, state0=None, aj_states=None, dt=None,**kwargs):
        return self.model_call(
            self.aj_odes_posterior, self.expand_input_out,in_x, inputs, state0=state0, aj_states=aj_states, dt=dt, **kwargs
        )

    def forward_prediction(self,inputs, state0=None, aj_states=None, dt=None, **kwargs):
        return self.model_call(
            self.aj_odes_forward, self.expand_input,inputs,inputs, state0=state0, aj_states=aj_states, dt=dt, **kwargs
        )
    """
    modelcall,给定初始状态，将输入扔进去，更新状态，预测
    """
    def model_call(self, model, expand_cell, in_x,inputs , state0=None, aj_states=None, dt=None, scheme=None,**kwargs):
        """
        :param model: aj_odes
        :param expand_cell: The model expanding inputs with size(..., k_in) to high-level feature (..., k_h)
        :param inputs:  (batch_size, seq_len, k_in)
        :param state0: The  initial state of ode nets
        :param aj_states: Given aj states in each position
        :param dt:  (batch_size, seq_len, 1)
        :param kwargs:
        :return: outputs (bs, len, k_out), states (bs, len, k_h)
        """

        state = state0
        outputs = []
        states = []
        inputs = expand_cell(inputs)
        inputs = torch.cat([in_x, inputs], dim=-1)
        t = torch.arange(start=0, end=inputs.shape[1]/10, step=0.1).cuda()
        if self.cell_type == 'cde':
            train_coeffs = natural_cubic_spline_coeffs(t, in_x)
            spline = NaturalCubicSpline(t, train_coeffs)
        if dt is None:
            dt = torch.ones(*inputs.size()[:2], device=inputs.device).unsqueeze(dim=-1) / 10

        for i in range(inputs.size(1)):
            x0 = inputs[:, i, :]
            dt_i = dt[:, i, :]
            in_x_i = in_x[:, i, :]
            t_i = t[i]
            if aj_states is not None:
                aj_state_i = aj_states[:, i, :]
            elif self.use_learned_switch and self.cell_type != 'one' and state is not None:
                aj_state_i = self._learned_next_state(prev_state=state, x_in=in_x_i, dt=dt_i)
            else:
                aj_state_i = None
            if self.cell_type == 'cde':
                output, state = model(state, x0, dt=dt_i, new_s=aj_state_i,x_in=in_x_i,t=t_i,dx_dt=spline.derivative)
            else:
                output, state = model(state, x0, dt=dt_i, new_s=aj_state_i, x_in=in_x_i, t=t_i)
            outputs.append(output)
            states.append(state)

        outputs = torch.stack(outputs, dim=1)  # outputs: (batch, seq_len, 2)
        states = torch.stack(states, dim=1)

        return outputs, states

    def select_aj_states(self, states):
        return self.aj_odes_forward.select_aj_states(states)

    def generate_state0(self, inputs, outputs, aj_states=None, dt=None, last=True):
        """

        :param in_out_seqs: bs, len, k_in+k_out
        :param dt:
        :param last:
        :return:
        """
        outputs, states = self.forward_posterior(inputs,torch.cat([inputs, outputs], dim=-1), aj_states=aj_states, dt=dt)

        return states[:, -1] if last else states

    def encoding_plus_predict(self, X_tn, dt_tn, history_Y_tn, history_s_tn, history_length, future_s_tn=None):
        """

        :param X_tn: Inputs with shape (bs, la+lb, k_in)    la+lb过去序列的长度和未来序列的长度
        :param dt_tn: Time deltas with shape (bs, la+lb, 1)  时间，也是la+lb的长度
        :param history_Y_tn: shape(bs, la, k_out)      历史的y的长度
        :param history_s_tn: shape(bs, la, 1)          过去的状态标记，手工打的标签
        :param history_length: la
        :param future_s_tn: shape(bs, lb, 1)              未来的(验证集给了
        :return:
        """

        assert history_s_tn.shape[1] == history_length

        history_X_tn, predicted_X_tn = X_tn[:, :history_length], X_tn[:, history_length:]
        history_dt_tn, predicted_dt_tn = dt_tn[:, :history_length], dt_tn[:, history_length:]

        # Y_pred, h_pred = model(X_tn, state0=htrain_pred[:, -1, :], dt=dt_tn)
        Y_pred, h_pred = self.forward_prediction(
            predicted_X_tn,
            state0=self.generate_state0(history_X_tn, history_Y_tn, history_s_tn, history_dt_tn),
            aj_states=future_s_tn,
            dt=predicted_dt_tn)

        return Y_pred, h_pred
