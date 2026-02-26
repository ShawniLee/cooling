#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wrapper for NFA-ODE model in train_with_prob_heads.py without modifying source."""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import torch.nn.functional as F
import numpy as np
from torch import optim
from torch.utils.data import DataLoader

# Import from project root (/data/Code/cooling)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.append(_ROOT_DIR)

import train_with_prob_heads as twph  # noqa: E402
from data.loader import collate_transition_batch  # noqa: E402


class NFAODEWrapper:
    """NFA-ODE segment-level trainer/evaluator using existing AJ-MIMO implementation."""

    def __init__(
        self,
        num_states: int,
        input_dim: int,
        k_h: int = 20,
        state_emb_dim: int = 8,
        ode_scheme: str = "euler",
        device: str = "cpu",
    ):
        twph.maybe_import_torchdiffeq()

        self.num_states = int(num_states)
        self.input_dim = int(input_dim)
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

        self.weibull_nll = twph.WeibullNLL()
        self.local_to_model_idx: Optional[torch.Tensor] = None

    def configure_state_mapping(
        self,
        local_state_map: Dict[int, int],
        model_state_map: Optional[Dict[int, int]] = None,
    ) -> None:
        """Set mapping from local state indices to model state indices."""
        if model_state_map is None:
            idx = torch.arange(self.num_states, dtype=torch.long, device=self.device)
            self.local_to_model_idx = idx
            return

        local_raw = set(local_state_map.keys())
        model_raw = set(model_state_map.keys())
        if local_raw != model_raw:
            miss_l = sorted(model_raw - local_raw)
            miss_m = sorted(local_raw - model_raw)
            raise RuntimeError(
                f"State-map mismatch between local dataset and checkpoint: "
                f"missing_in_local={miss_l[:10]}, missing_in_model={miss_m[:10]}"
            )

        if len(model_state_map) != self.num_states:
            raise RuntimeError(
                f"Model state count mismatch: wrapper num_states={self.num_states}, "
                f"checkpoint states={len(model_state_map)}"
            )

        arr = np.zeros((self.num_states,), dtype=np.int64)
        for raw_state, local_idx in local_state_map.items():
            arr[int(local_idx)] = int(model_state_map[int(raw_state)])
        self.local_to_model_idx = torch.tensor(arr, dtype=torch.long, device=self.device)

    def load_pretrained_checkpoint(self, checkpoint_path: str, local_state_map: Dict[int, int]) -> None:
        """Load pretrained NFA-ODE checkpoint and align state index mapping."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        model_state = ckpt["model_state"]
        ckpt_state_map = ckpt.get("state_map", None)
        self.configure_state_mapping(local_state_map=local_state_map, model_state_map=ckpt_state_map)
        incompatible = self.model.load_state_dict(model_state, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if missing:
            print(f"[NFA-ODE] checkpoint missing keys (first 5): {missing[:5]} (total={len(missing)})")
        if unexpected:
            print(f"[NFA-ODE] checkpoint unexpected keys (first 5): {unexpected[:5]} (total={len(unexpected)})")
        self.model.eval()
        print(f"[NFA-ODE] loaded pretrained checkpoint: {checkpoint_path}")

    def _map_local_to_model(self, state_idx: torch.Tensor) -> torch.Tensor:
        if self.local_to_model_idx is None:
            return state_idx
        return self.local_to_model_idx[state_idx]

    def _reorder_probs_model_to_local(self, probs_model: torch.Tensor) -> torch.Tensor:
        if self.local_to_model_idx is None:
            return probs_model
        # local column i should read probability from model column map[i].
        return probs_model.index_select(dim=1, index=self.local_to_model_idx)

    def _reorder_logits_model_to_local(self, logits_model: torch.Tensor) -> torch.Tensor:
        if self.local_to_model_idx is None:
            return logits_model
        return logits_model.index_select(dim=1, index=self.local_to_model_idx)

    def _build_aj_states(self, lengths: torch.Tensor, s_curr: torch.Tensor, s_next: torch.Tensor, max_len: int) -> torch.Tensor:
        bs = int(lengths.shape[0])
        aj_states = s_next.view(bs, 1).repeat(1, max_len)
        for i in range(bs):
            li = int(lengths[i].item())
            if li <= 0:
                continue
            aj_states[i, :li] = s_curr[i]
            aj_states[i, li - 1] = s_next[i]
        return aj_states.unsqueeze(-1).long()

    def _build_state0(self, s_curr: torch.Tensor) -> torch.Tensor:
        bs = int(s_curr.shape[0])
        state0 = torch.zeros(bs, self.model.k_h + self.model.k_out + 2, device=self.device)
        state0[:, -1] = s_curr.float()
        return state0

    def _forward_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = batch["x"].to(self.device)
        dt = batch["dt"].to(self.device)
        lengths = batch["lengths"].to(self.device)
        s_curr_local = batch["s_curr"].to(self.device)
        s_next_local = batch["s_next"].to(self.device)
        s_curr_model = self._map_local_to_model(s_curr_local)
        s_next_model = self._map_local_to_model(s_next_local)

        max_len = int(x.shape[1])
        aj_states = self._build_aj_states(lengths, s_curr_model, s_next_model, max_len=max_len).to(self.device)
        state0 = self._build_state0(s_curr_model)

        pred = self.model.forward_prediction(inputs=x, state0=state0, aj_states=aj_states, dt=dt)
        trans_logits = pred.get("trans_logits", None)
        trans_probs = pred["trans_probs"]
        tau_params = pred["tau_params"]

        last_idx = lengths - 1
        row_idx = torch.arange(x.shape[0], device=self.device)
        if trans_logits is not None:
            logits_last_model = trans_logits[row_idx, last_idx, :]
            logits_last_local = self._reorder_logits_model_to_local(logits_last_model)
        else:
            logits_last_model = None
            logits_last_local = None
        p_last_model = trans_probs[row_idx, last_idx, :]
        p_last_local = self._reorder_probs_model_to_local(p_last_model)
        tau_last = tau_params[row_idx, last_idx, :]

        p_bad = torch.isnan(p_last_model).any(dim=-1)
        if bool(p_bad.any().item()):
            p_last_model[p_bad] = 1.0 / float(self.num_states)
            p_last_local[p_bad] = 1.0 / float(self.num_states)
            if logits_last_model is not None:
                logits_last_model[p_bad] = 0.0
                logits_last_local[p_bad] = 0.0

        tau_bad = torch.isnan(tau_last).any(dim=-1)
        if bool(tau_bad.any().item()):
            fallback_scale = batch["tau"].to(self.device).mean().clamp_min(1e-3)
            tau_last[tau_bad, 0] = 1.0
            tau_last[tau_bad, 1] = fallback_scale

        return {
            "p_next": p_last_local,
            "p_next_model": p_last_model,
            "p_next_logits": logits_last_local,
            "p_next_logits_model": logits_last_model,
            "tau_params": tau_last,
            "s_next": s_next_local,
            "s_next_model": s_next_model,
            "tau": batch["tau"].to(self.device),
            "is_negative": batch["is_negative"].to(self.device),
            "lengths": lengths,
        }

    def fit(
        self,
        train_dataset,
        val_dataset,
        epochs: int = 5,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_tau: float = 1.0,
        num_workers: int = 0,
    ) -> None:
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_transition_batch,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_transition_batch,
        )

        best_val = float("inf")
        best_state: Optional[Dict] = None

        for ep in range(1, epochs + 1):
            self.model.train()
            total_loss = 0.0
            total_n = 0

            for batch in train_loader:
                out = self._forward_batch(batch)
                p_next = out["p_next_model"]
                p_next_logits = out["p_next_logits_model"]
                tau_params = out["tau_params"]
                y_next = out["s_next_model"]
                tau = out["tau"].clamp_min(1e-6)

                if p_next_logits is not None:
                    ce = F.cross_entropy(p_next_logits, y_next)
                else:
                    ce = F.nll_loss(torch.log(p_next.clamp_min(1e-8)), y_next)
                tau_loss = self.weibull_nll(tau_params, tau)
                loss = ce + weight_tau * tau_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                bs = int(y_next.shape[0])
                total_loss += float(loss.item()) * bs
                total_n += bs

            val_loss = self._eval_loss(val_loader, weight_tau=weight_tau)
            tr_loss = total_loss / max(1, total_n)
            print(f"[NFA-ODE] epoch={ep}/{epochs} train_loss={tr_loss:.5f} val_loss={val_loss:.5f}")

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)

    @torch.no_grad()
    def _eval_loss(self, data_loader: DataLoader, weight_tau: float = 1.0) -> float:
        self.model.eval()
        total = 0.0
        total_n = 0
        for batch in data_loader:
            out = self._forward_batch(batch)
            p_next = out["p_next_model"]
            p_next_logits = out["p_next_logits_model"]
            tau_params = out["tau_params"]
            y_next = out["s_next_model"]
            tau = out["tau"].clamp_min(1e-6)

            if p_next_logits is not None:
                ce = F.cross_entropy(p_next_logits, y_next)
            else:
                ce = F.nll_loss(torch.log(p_next.clamp_min(1e-8)), y_next)
            tau_loss = self.weibull_nll(tau_params, tau)
            loss = ce + weight_tau * tau_loss

            bs = int(y_next.shape[0])
            total += float(loss.item()) * bs
            total_n += bs
        return total / max(1, total_n)

    @torch.no_grad()
    def predict_dataset(
        self,
        dataset,
        batch_size: int = 64,
        num_workers: int = 0,
        log_prefix: str = "NFA-ODE",
        log_every_batches: int = 10,
        verbose: bool = False,
    ) -> Dict[str, np.ndarray]:
        self.model.eval()
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_transition_batch,
        )

        all_p = []
        all_tau = []
        all_next = []
        all_dwell = []
        all_neg = []
        all_lengths = []

        total_batches = len(loader)
        if verbose:
            print(
                f"[{log_prefix}] predict start: samples={len(dataset)}, "
                f"batch_size={batch_size}, num_batches={total_batches}"
            )

        for batch_idx, batch in enumerate(loader, start=1):
            out = self._forward_batch(batch)
            all_p.append(out["p_next"].cpu().numpy())
            all_tau.append(out["tau_params"].cpu().numpy())
            all_next.append(out["s_next"].cpu().numpy())
            all_dwell.append(out["tau"].cpu().numpy())
            all_neg.append(out["is_negative"].cpu().numpy())
            all_lengths.append(out["lengths"].cpu().numpy())
            if verbose and (
                batch_idx == 1
                or batch_idx == total_batches
                or batch_idx % max(1, log_every_batches) == 0
            ):
                print(f"[{log_prefix}] predict progress: batch={batch_idx}/{total_batches}")

        if verbose:
            print(f"[{log_prefix}] predict done")

        return {
            "p_next": np.concatenate(all_p, axis=0),
            "tau_params": np.concatenate(all_tau, axis=0),
            "s_next": np.concatenate(all_next, axis=0),
            "tau": np.concatenate(all_dwell, axis=0),
            "is_negative": np.concatenate(all_neg, axis=0),
            "lengths": np.concatenate(all_lengths, axis=0),
        }
