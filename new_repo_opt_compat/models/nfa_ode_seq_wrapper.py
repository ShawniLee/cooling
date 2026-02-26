#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sequence-level NFA-ODE wrapper aligned with posterior+history inference."""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

os.environ.setdefault("KMP_USE_SHM", "0")

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.append(_ROOT_DIR)

import train_with_prob_heads as twph  # noqa: E402


class NFAODESequenceWrapper:
    """NFA-ODE wrapper using sequence context for per-transition scoring."""

    def __init__(
        self,
        num_states: int,
        input_dim: int,
        history_len: int = 10,
        k_h: int = 10,
        state_emb_dim: int = 8,
        ode_scheme: str = "euler",
        device: str = "cpu",
        stateless_eval: bool = False,
    ):
        twph.maybe_import_torchdiffeq()
        self.num_states = int(num_states)
        self.input_dim = int(input_dim)
        self.history_len = int(history_len)
        self.stateless_eval = bool(stateless_eval)
        self.device = torch.device(device)

        y_mean = np.array([0.0], dtype=np.float32)
        y_std = np.array([1.0], dtype=np.float32)
        self.model = twph.build_model(
            num_states=self.num_states,
            k_in=self.input_dim,
            k_out=1,
            y_mean=y_mean,
            y_std=y_std,
            k_h=k_h,
            state_emb_dim=state_emb_dim,
            ode_scheme=ode_scheme,
        ).to(self.device)

        self.local_to_model_idx: Optional[torch.Tensor] = None
        self.tau_param_dim = self._infer_tau_param_dim()

    def configure_state_mapping(
        self,
        local_state_map: Dict[int, int],
        model_state_map: Optional[Dict[int, int]] = None,
    ) -> None:
        if model_state_map is None:
            self.local_to_model_idx = torch.arange(self.num_states, dtype=torch.long, device=self.device)
            return

        if set(local_state_map.keys()) != set(model_state_map.keys()):
            raise RuntimeError("State-map mismatch between dataset and checkpoint.")

        arr = np.zeros((self.num_states,), dtype=np.int64)
        for raw_state, local_idx in local_state_map.items():
            arr[int(local_idx)] = int(model_state_map[int(raw_state)])
        self.local_to_model_idx = torch.tensor(arr, dtype=torch.long, device=self.device)

    def load_pretrained_checkpoint(self, checkpoint_path: str, local_state_map: Dict[int, int]) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.configure_state_mapping(local_state_map=local_state_map, model_state_map=ckpt.get("state_map", None))
        model_state = ckpt["model_state"]
        try:
            self.model.load_state_dict(model_state, strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                "[NFA-SEQ] strict checkpoint load failed. "
                "Legacy key remap is disabled in this repo; please use a checkpoint "
                "trained with the exact same model code."
            ) from e
        self.model.eval()
        print(f"[NFA-SEQ] loaded pretrained checkpoint: {checkpoint_path}")

    def _map_local_to_model(self, idx: int) -> int:
        if self.local_to_model_idx is None:
            return int(idx)
        return int(self.local_to_model_idx[int(idx)].item())

    def _reorder_probs_model_to_local(self, probs_model: np.ndarray) -> np.ndarray:
        if self.local_to_model_idx is None:
            return probs_model
        order = self.local_to_model_idx.detach().cpu().numpy().astype(np.int64)
        return probs_model[order]

    def _infer_tau_param_dim(self) -> int:
        prob_heads = getattr(getattr(self.model, "aj_odes_forward", None), "prob_heads", None)
        num_tau_components = getattr(prob_heads, "num_tau_components", None)
        if num_tau_components is None:
            return 6
        try:
            return max(1, int(num_tau_components)) * 3
        except (TypeError, ValueError):
            return 6

    def _tau_fallback_vector(self, tau_value: float, tau_param_dim: Optional[int] = None) -> np.ndarray:
        tau_dim = self.tau_param_dim if tau_param_dim is None else int(tau_param_dim)
        tau_safe = max(float(tau_value), 1e-3)
        if tau_dim >= 3 and (tau_dim % 3 == 0):
            num_mix = tau_dim // 3
            log_pi = np.zeros((num_mix,), dtype=np.float32)
            mu = np.full((num_mix,), np.log(tau_safe), dtype=np.float32)
            sigma = np.ones((num_mix,), dtype=np.float32)
            return np.concatenate([log_pi, mu, sigma], axis=0)
        if tau_dim == 2:
            return np.array([1.0, tau_safe], dtype=np.float32)
        vec = np.zeros((max(1, tau_dim),), dtype=np.float32)
        vec[-1] = tau_safe
        return vec

    @torch.no_grad()
    def predict_dataset(
        self,
        dataset,
        batch_size: int = 1,
        num_workers: int = 0,
        log_prefix: str = "NFA-SEQ",
        log_every_batches: int = 20,
        verbose: bool = False,
    ) -> Dict[str, np.ndarray]:
        batch_size = max(1, int(batch_size))
        _ = num_workers
        self.model.eval()

        if not hasattr(dataset, "get_event_context"):
            raise RuntimeError("Dataset must provide get_event_context() for sequence-level NFA inference.")

        n = len(dataset)
        local_to_model_np = (
            None
            if self.local_to_model_idx is None
            else self.local_to_model_idx.detach().cpu().numpy().astype(np.int64)
        )

        all_p = [None] * n
        all_tau = [None] * n
        all_next = [None] * n
        all_dwell = [None] * n
        all_neg = [None] * n
        all_lengths = [None] * n

        if batch_size > 1 and hasattr(dataset, "events"):
            sorted_indices = sorted(
                range(n),
                key=lambda i: int(np.asarray(dataset.events[i]["x"]).shape[0]),
            )
            process_batches = []
            ptr = 0
            while ptr < n:
                curr_len = int(np.asarray(dataset.events[sorted_indices[ptr]]["x"]).shape[0])
                end = ptr + 1
                while end < n and (end - ptr) < batch_size and int(
                    np.asarray(dataset.events[sorted_indices[end]]["x"]).shape[0]
                ) == curr_len:
                    end += 1
                process_batches.append(sorted_indices[ptr:end])
                ptr = end
        else:
            process_batches = [list(range(start, min(n, start + batch_size))) for start in range(0, n, batch_size)]

        n_batches = len(process_batches)
        if verbose:
            print(
                f"[{log_prefix}] predict start: events={n}, batch_size={batch_size}, "
                f"num_batches={n_batches}, history_len={self.history_len}, "
                f"stateless_eval={self.stateless_eval}"
            )

        processed_count = 0
        for batch_id, batch_indices in enumerate(process_batches, start=1):
            ctx_batch = [dataset.get_event_context(i, history_len=self.history_len) for i in batch_indices]
            bs = len(ctx_batch)
            processed_count += bs

            p_batch = [None] * bs
            tau_batch = [None] * bs
            tau_param_dim_batch = int(self.tau_param_dim)

            valid_local_idx = []
            valid_ctx = []
            empty_future_local_idx = []
            for bi, (global_idx, ctx) in enumerate(zip(batch_indices, ctx_batch)):
                s_next_local = int(ctx["s_next"])
                fut_len = int(np.asarray(ctx["fut_x"]).shape[0])
                all_next[global_idx] = s_next_local
                all_dwell[global_idx] = float(ctx["tau"])
                all_neg[global_idx] = int(ctx["is_negative"])
                all_lengths[global_idx] = fut_len

                if fut_len <= 0:
                    p_batch[bi] = np.full((self.num_states,), 1.0 / float(self.num_states), dtype=np.float32)
                    empty_future_local_idx.append(bi)
                    continue

                valid_local_idx.append(bi)
                valid_ctx.append(ctx)

            if valid_ctx:
                m = len(valid_ctx)
                s_curr_model = np.zeros((m,), dtype=np.int64)
                s_next_model = np.zeros((m,), dtype=np.int64)
                pre_lens = np.zeros((m,), dtype=np.int64)
                fut_lens = np.zeros((m,), dtype=np.int64)

                pre_x_list, pre_y_list, pre_dt_list, pre_states_model_list = [], [], [], []
                fut_x_list, fut_dt_list = [], []

                for vi, ctx in enumerate(valid_ctx):
                    s_curr_local = int(ctx["s_curr"])
                    s_next_local = int(ctx["s_next"])
                    s_curr_model[vi] = self._map_local_to_model(s_curr_local)
                    s_next_model[vi] = self._map_local_to_model(s_next_local)

                    fut_x_np = np.asarray(ctx["fut_x"], dtype=np.float32)
                    fut_dt_np = np.asarray(ctx["fut_dt"], dtype=np.float32)

                    if not self.stateless_eval:
                        pre_x_np = np.asarray(ctx["pre_x"], dtype=np.float32)
                        pre_y_np = np.asarray(ctx["pre_y"], dtype=np.float32)
                        pre_dt_np = np.asarray(ctx["pre_dt"], dtype=np.float32)
                        pre_states_np = np.asarray(ctx["pre_states"], dtype=np.int64)
                        if local_to_model_np is None:
                            pre_states_model_np = pre_states_np
                        else:
                            pre_states_model_np = local_to_model_np[pre_states_np]
                        pre_lens[vi] = int(pre_x_np.shape[0])
                        pre_x_list.append(pre_x_np)
                        pre_y_list.append(pre_y_np)
                        pre_dt_list.append(pre_dt_np)
                        pre_states_model_list.append(pre_states_model_np)
                    else:
                        pre_lens[vi] = 0
                    fut_lens[vi] = int(fut_x_np.shape[0])
                    fut_x_list.append(fut_x_np)
                    fut_dt_list.append(fut_dt_np)

                state0 = torch.zeros((m, self.model.k_h + self.model.k_out + 2), dtype=torch.float32, device=self.device)
                state0[:, -1] = torch.as_tensor(s_curr_model, dtype=torch.float32, device=self.device)

                have_pre = pre_lens > 0
                if (not self.stateless_eval) and np.any(have_pre):
                    pre_idx_np = np.nonzero(have_pre)[0].astype(np.int64)
                    pre_count = int(pre_idx_np.shape[0])
                    max_pre_len = int(pre_lens[pre_idx_np].max())

                    pre_x = torch.zeros((pre_count, max_pre_len, self.input_dim), dtype=torch.float32, device=self.device)
                    pre_y = torch.zeros((pre_count, max_pre_len, 1), dtype=torch.float32, device=self.device)
                    pre_dt = torch.zeros((pre_count, max_pre_len, 1), dtype=torch.float32, device=self.device)
                    pre_states = torch.zeros((pre_count, max_pre_len, 1), dtype=torch.long, device=self.device)

                    for row, vi in enumerate(pre_idx_np.tolist()):
                        plen = int(pre_lens[vi])
                        pre_x[row, :plen, :] = torch.from_numpy(pre_x_list[vi]).to(self.device)
                        pre_y[row, :plen, :] = torch.from_numpy(pre_y_list[vi]).to(self.device)
                        pre_dt[row, :plen, 0] = torch.from_numpy(pre_dt_list[vi]).to(self.device)
                        pre_states[row, :plen, 0] = torch.from_numpy(pre_states_model_list[vi]).to(self.device)

                    posterior = self.model.forward_posterior(
                        in_x=pre_x,
                        inputs=torch.cat([pre_x, pre_y], dim=-1),
                        aj_states=pre_states,
                        dt=pre_dt,
                    )

                    row_idx = torch.arange(pre_count, device=self.device, dtype=torch.long)
                    last_idx = torch.as_tensor(pre_lens[pre_idx_np] - 1, dtype=torch.long, device=self.device)
                    target_idx = torch.as_tensor(pre_idx_np, dtype=torch.long, device=self.device)
                    state0[target_idx] = posterior["states"][row_idx, last_idx, :].detach()

                max_fut_len = int(fut_lens.max())
                fut_x = torch.zeros((m, max_fut_len, self.input_dim), dtype=torch.float32, device=self.device)
                fut_dt = torch.zeros((m, max_fut_len, 1), dtype=torch.float32, device=self.device)
                aj_states = torch.zeros((m, max_fut_len, 1), dtype=torch.long, device=self.device)

                for vi in range(m):
                    flen = int(fut_lens[vi])
                    fut_x[vi, :flen, :] = torch.from_numpy(fut_x_list[vi]).to(self.device)
                    fut_dt[vi, :flen, 0] = torch.from_numpy(fut_dt_list[vi]).to(self.device)
                    aj_states[vi, :flen, 0] = int(s_curr_model[vi])
                    aj_states[vi, flen - 1, 0] = int(s_next_model[vi])

                pred = self.model.forward_prediction(
                    inputs=fut_x,
                    state0=state0,
                    aj_states=aj_states,
                    dt=fut_dt,
                )

                row_idx = torch.arange(m, device=self.device, dtype=torch.long)
                last_idx = torch.as_tensor(fut_lens - 1, dtype=torch.long, device=self.device)
                p_model = pred["trans_probs"][row_idx, last_idx, :].detach().cpu().numpy().astype(np.float32)
                tau_last = pred["tau_params"][row_idx, last_idx, :].detach().cpu().numpy().astype(np.float32)
                tau_param_dim_batch = int(tau_last.shape[1])
                self.tau_param_dim = tau_param_dim_batch
                if local_to_model_np is None:
                    p_local_batch = p_model
                else:
                    p_local_batch = p_model[:, local_to_model_np]

                for vi, bi in enumerate(valid_local_idx):
                    p_local = p_local_batch[vi]
                    tau_val = tau_last[vi]
                    if np.any(np.isnan(p_local)):
                        p_local = np.full((self.num_states,), 1.0 / float(self.num_states), dtype=np.float32)
                    if np.any(np.isnan(tau_val)):
                        tau_val = self._tau_fallback_vector(
                            tau_value=float(ctx_batch[bi]["tau"]),
                            tau_param_dim=tau_param_dim_batch,
                        )
                    p_batch[bi] = p_local.astype(np.float32)
                    tau_batch[bi] = tau_val.astype(np.float32)

            for bi in empty_future_local_idx:
                tau_batch[bi] = self._tau_fallback_vector(
                    tau_value=float(ctx_batch[bi]["tau"]),
                    tau_param_dim=tau_param_dim_batch,
                )

            for bi, global_idx in enumerate(batch_indices):
                all_p[global_idx] = p_batch[bi]
                all_tau[global_idx] = tau_batch[bi]

            if verbose and (
                batch_id == 1
                or batch_id == n_batches
                or (batch_id % max(1, log_every_batches) == 0)
            ):
                print(f"[{log_prefix}] predict progress: batch={batch_id}/{n_batches}, event={processed_count}/{n}")

        if verbose:
            print(f"[{log_prefix}] predict done")

        if any(v is None for v in all_p) or any(v is None for v in all_tau):
            raise RuntimeError(f"[{log_prefix}] internal error: incomplete batched predictions.")

        return {
            "p_next": np.asarray(all_p, dtype=np.float32),
            "tau_params": np.asarray(all_tau, dtype=np.float32),
            "s_next": np.asarray(all_next, dtype=np.int64),
            "tau": np.asarray(all_dwell, dtype=np.float32),
            "is_negative": np.asarray(all_neg, dtype=np.int64),
            "lengths": np.asarray(all_lengths, dtype=np.int64),
        }
