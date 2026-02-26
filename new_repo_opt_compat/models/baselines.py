#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Baseline models: B1 (Semi-Markov), B2 (Discrete Encoder), B3 (Naive ODE)."""

from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import weibull_min
from torch import optim
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader

from data.loader import collate_transition_batch


def weibull_nll_from_params(params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    kappa = params[:, 0].clamp_min(1e-6)
    lam = params[:, 1].clamp_min(1e-6)
    tau = tau.clamp_min(1e-6)
    log_pdf = (
        torch.log(kappa)
        - torch.log(lam)
        + (kappa - 1.0) * (torch.log(tau) - torch.log(lam))
        - (tau / lam) ** kappa
    )
    return -log_pdf.mean()


def _train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: optim.Optimizer,
    epochs: int,
    device: torch.device,
    has_tau_head: bool,
    weight_tau: float = 1.0,
    tag: str = "model",
) -> None:
    best_val = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        tr_total = 0.0
        tr_n = 0

        for batch in train_loader:
            x = batch["x"].to(device)
            dt = batch["dt"].to(device)
            lengths = batch["lengths"].to(device)
            s_curr = batch["s_curr"].to(device)
            s_next = batch["s_next"].to(device)
            tau = batch["tau"].to(device)

            out = model(x=x, dt=dt, lengths=lengths, s_curr=s_curr)
            logits = out["logits"]
            ce = F.cross_entropy(logits, s_next)

            loss = ce
            if has_tau_head:
                tau_params = out["tau_params"]
                tau_loss = weibull_nll_from_params(tau_params, tau)
                loss = loss + weight_tau * tau_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = int(s_next.shape[0])
            tr_total += float(loss.item()) * bs
            tr_n += bs

        val_loss = _eval_loop(
            model=model,
            loader=val_loader,
            device=device,
            has_tau_head=has_tau_head,
            weight_tau=weight_tau,
        )
        train_loss = tr_total / max(1, tr_n)
        print(f"[{tag}] epoch={ep}/{epochs} train_loss={train_loss:.5f} val_loss={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)


@torch.no_grad()
def _eval_loop(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    has_tau_head: bool,
    weight_tau: float = 1.0,
) -> float:
    model.eval()
    total = 0.0
    n = 0
    for batch in loader:
        x = batch["x"].to(device)
        dt = batch["dt"].to(device)
        lengths = batch["lengths"].to(device)
        s_curr = batch["s_curr"].to(device)
        s_next = batch["s_next"].to(device)
        tau = batch["tau"].to(device)

        out = model(x=x, dt=dt, lengths=lengths, s_curr=s_curr)
        logits = out["logits"]
        ce = F.cross_entropy(logits, s_next)
        loss = ce
        if has_tau_head:
            tau_params = out["tau_params"]
            tau_loss = weibull_nll_from_params(tau_params, tau)
            loss = loss + weight_tau * tau_loss

        bs = int(s_next.shape[0])
        total += float(loss.item()) * bs
        n += bs
    return total / max(1, n)


@torch.no_grad()
def _predict_neural_model(
    model: nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    has_tau_head: bool,
    num_workers: int = 0,
    log_prefix: str = "model",
    log_every_batches: int = 10,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_transition_batch,
    )

    model.eval()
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
        x = batch["x"].to(device)
        dt = batch["dt"].to(device)
        lengths = batch["lengths"].to(device)
        s_curr = batch["s_curr"].to(device)

        out = model(x=x, dt=dt, lengths=lengths, s_curr=s_curr)
        all_p.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
        if has_tau_head:
            all_tau.append(out["tau_params"].cpu().numpy())

        all_next.append(batch["s_next"].cpu().numpy())
        all_dwell.append(batch["tau"].cpu().numpy())
        all_neg.append(batch["is_negative"].cpu().numpy())
        all_lengths.append(batch["lengths"].cpu().numpy())
        if verbose and (
            batch_idx == 1
            or batch_idx == total_batches
            or batch_idx % max(1, log_every_batches) == 0
        ):
            print(f"[{log_prefix}] predict progress: batch={batch_idx}/{total_batches}")

    if verbose:
        print(f"[{log_prefix}] predict done")

    tau_params = np.concatenate(all_tau, axis=0) if has_tau_head else None
    return {
        "p_next": np.concatenate(all_p, axis=0),
        "tau_params": tau_params,
        "s_next": np.concatenate(all_next, axis=0),
        "tau": np.concatenate(all_dwell, axis=0),
        "is_negative": np.concatenate(all_neg, axis=0),
        "lengths": np.concatenate(all_lengths, axis=0),
    }


class SemiMarkovBaseline:
    """B1: Semi-Markov baseline with transition-frequency + state-wise Weibull MLE."""

    def __init__(self, num_states: int, alpha: float = 1e-3):
        self.num_states = int(num_states)
        self.alpha = float(alpha)
        self.trans_mat = np.full((self.num_states, self.num_states), 1.0 / self.num_states, dtype=np.float64)
        self.weibull_params = np.ones((self.num_states, 2), dtype=np.float64)

    def fit(self, train_dataset) -> None:
        counts = np.zeros((self.num_states, self.num_states), dtype=np.float64)
        tau_by_state = [[] for _ in range(self.num_states)]

        for e in train_dataset.events:
            i = int(e["s_curr"])
            j = int(e["s_next"])
            counts[i, j] += 1.0
            tau_by_state[i].append(float(e["tau"]))

        counts = counts + self.alpha
        row_sum = counts.sum(axis=1, keepdims=True)
        self.trans_mat = counts / np.clip(row_sum, 1e-12, None)

        for s in range(self.num_states):
            values = np.asarray(tau_by_state[s], dtype=np.float64)
            if values.size == 0:
                self.weibull_params[s] = np.array([1.0, 1.0], dtype=np.float64)
                continue

            values = np.clip(values, 1e-6, None)
            try:
                shape, loc, scale = weibull_min.fit(values, floc=0.0)
                if (not np.isfinite(shape)) or (not np.isfinite(scale)) or shape <= 0 or scale <= 0:
                    raise ValueError("invalid weibull fit")
            except Exception:
                shape = 1.0
                scale = float(np.mean(values))
            self.weibull_params[s] = np.array([float(shape), float(max(scale, 1e-6))], dtype=np.float64)

        print(f"[B1] fitted transition matrix and Weibull parameters for {self.num_states} states")

    def predict_dataset(
        self,
        dataset,
        log_prefix: str = "B1-SemiMarkov",
        verbose: bool = False,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        _ = kwargs
        if verbose:
            print(f"[{log_prefix}] predict start: samples={len(dataset)}")
        s_curr = np.asarray([int(e["s_curr"]) for e in dataset.events], dtype=np.int64)
        p_next = self.trans_mat[s_curr]
        tau_params = self.weibull_params[s_curr]
        if verbose:
            print(f"[{log_prefix}] predict done")

        return {
            "p_next": p_next.astype(np.float32),
            "tau_params": tau_params.astype(np.float32),
            "s_next": np.asarray([int(e["s_next"]) for e in dataset.events], dtype=np.int64),
            "tau": np.asarray([float(e["tau"]) for e in dataset.events], dtype=np.float32),
            "is_negative": np.asarray([int(e["is_negative"]) for e in dataset.events], dtype=np.int64),
            "lengths": np.asarray([int(e["x"].shape[0]) for e in dataset.events], dtype=np.int64),
        }

    def save_checkpoint(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "model_type": "SemiMarkovBaseline",
            "num_states": int(self.num_states),
            "alpha": float(self.alpha),
            "trans_mat": self.trans_mat.astype(np.float64),
            "weibull_params": self.weibull_params.astype(np.float64),
        }
        torch.save(payload, path)
        print(f"[B1] checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        if ckpt.get("model_type") != "SemiMarkovBaseline":
            raise RuntimeError(f"[B1] invalid checkpoint type: {ckpt.get('model_type')}")
        num_states = int(ckpt["num_states"])
        if num_states != self.num_states:
            raise RuntimeError(f"[B1] num_states mismatch: ckpt={num_states} current={self.num_states}")
        self.alpha = float(ckpt.get("alpha", self.alpha))
        self.trans_mat = np.asarray(ckpt["trans_mat"], dtype=np.float64)
        self.weibull_params = np.asarray(ckpt["weibull_params"], dtype=np.float64)
        print(f"[B1] checkpoint loaded: {path}")


class DiscreteDualHeadNet(nn.Module):
    """B2 network: GRU/Transformer encoder + transition head + Weibull head."""

    def __init__(
        self,
        input_dim: int,
        num_states: int,
        encoder_type: str = "gru",
        d_model: int = 64,
        n_layers: int = 2,
        state_emb_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.num_states = int(num_states)
        self.d_model = int(d_model)

        if encoder_type == "gru":
            self.encoder = nn.GRU(
                input_size=input_dim,
                hidden_size=d_model,
                num_layers=n_layers,
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0.0,
            )
            self.input_proj = None
            self.transformer = None
        elif encoder_type == "transformer":
            self.encoder = None
            self.input_proj = nn.Linear(input_dim, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        else:
            raise ValueError(f"Unsupported encoder_type={encoder_type}")

        self.state_emb = nn.Embedding(num_states, state_emb_dim)
        head_in = d_model + state_emb_dim
        self.trans_head = nn.Sequential(
            nn.Linear(head_in, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_states),
        )
        self.tau_head = nn.Sequential(
            nn.Linear(head_in, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 2),
        )

    def _encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "gru":
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, h_n = self.encoder(packed)
            return h_n[-1]

        bs, max_len, _ = x.shape
        tok = self.input_proj(x)
        pos = self._sinusoidal_encoding(max_len, tok.shape[-1], tok.device)
        tok = tok + pos.unsqueeze(0)

        idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        valid_mask = idx < lengths.unsqueeze(1)
        out = self.transformer(tok, src_key_padding_mask=~valid_mask)

        denom = lengths.clamp_min(1).unsqueeze(-1).float()
        pooled = (out * valid_mask.unsqueeze(-1)).sum(dim=1) / denom
        return pooled

    @staticmethod
    def _sinusoidal_encoding(length: int, d_model: int, device: torch.device) -> torch.Tensor:
        position = torch.arange(length, device=device).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device).float() * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(length, d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x: torch.Tensor, dt: torch.Tensor, lengths: torch.Tensor, s_curr: torch.Tensor) -> Dict[str, torch.Tensor]:
        _ = dt  # kept for unified interface
        z = self._encode(x, lengths)
        s_embed = self.state_emb(s_curr)
        feat = torch.cat([z, s_embed], dim=-1)

        logits = self.trans_head(feat)
        tau_params = F.softplus(self.tau_head(feat)) + 1e-6
        return {"logits": logits, "tau_params": tau_params}


class DiscreteEncoderBaseline:
    """B2 wrapper with fit/predict APIs."""

    def __init__(
        self,
        input_dim: int,
        num_states: int,
        encoder_type: str = "gru",
        d_model: int = 64,
        n_layers: int = 2,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.input_dim = int(input_dim)
        self.num_states = int(num_states)
        self.encoder_type = str(encoder_type)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.model = DiscreteDualHeadNet(
            input_dim=input_dim,
            num_states=num_states,
            encoder_type=encoder_type,
            d_model=d_model,
            n_layers=n_layers,
        ).to(self.device)

    def fit(
        self,
        train_dataset,
        val_dataset,
        epochs: int = 10,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_tau: float = 1.0,
        num_workers: int = 0,
    ) -> None:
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
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        _train_loop(
            model=self.model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            epochs=epochs,
            device=self.device,
            has_tau_head=True,
            weight_tau=weight_tau,
            tag="B2",
        )

    def predict_dataset(
        self,
        dataset,
        batch_size: int = 128,
        num_workers: int = 0,
        log_prefix: str = "B2",
        log_every_batches: int = 10,
        verbose: bool = False,
    ) -> Dict[str, np.ndarray]:
        return _predict_neural_model(
            model=self.model,
            dataset=dataset,
            device=self.device,
            batch_size=batch_size,
            has_tau_head=True,
            num_workers=num_workers,
            log_prefix=log_prefix,
            log_every_batches=log_every_batches,
            verbose=verbose,
        )

    def save_checkpoint(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "model_type": "DiscreteEncoderBaseline",
            "input_dim": int(self.input_dim),
            "num_states": int(self.num_states),
            "encoder_type": self.encoder_type,
            "d_model": int(self.d_model),
            "n_layers": int(self.n_layers),
            "state_dict": self.model.state_dict(),
        }
        torch.save(payload, path)
        print(f"[B2] checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        if ckpt.get("model_type") != "DiscreteEncoderBaseline":
            raise RuntimeError(f"[B2] invalid checkpoint type: {ckpt.get('model_type')}")
        if int(ckpt["input_dim"]) != self.input_dim or int(ckpt["num_states"]) != self.num_states:
            raise RuntimeError(
                f"[B2] shape mismatch: ckpt input_dim/num_states="
                f"{ckpt['input_dim']}/{ckpt['num_states']} current={self.input_dim}/{self.num_states}"
            )
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        print(f"[B2] checkpoint loaded: {path}")


class NaiveODENet(nn.Module):
    """B3 network: single-layer neural ODE-like encoder + transition head only."""

    def __init__(self, input_dim: int, num_states: int, hidden_dim: int = 64, state_emb_dim: int = 16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_emb = nn.Embedding(num_states, state_emb_dim)
        self.f_theta = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.trans_head = nn.Sequential(
            nn.Linear(hidden_dim + state_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_states),
        )

    def _encode(self, x: torch.Tensor, dt: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        bs, max_len, _ = x.shape
        h = torch.zeros(bs, self.hidden_dim, device=x.device)
        for t in range(max_len):
            active = t < lengths
            if not bool(active.any().item()):
                break
            xt = x[:, t, :]
            dt_t = dt[:, t, 0].clamp_min(1e-5).unsqueeze(-1)
            dh = self.f_theta(torch.cat([h, xt], dim=-1))
            h_new = h + dt_t * dh
            h = torch.where(active.unsqueeze(-1), h_new, h)
        return h

    def forward(self, x: torch.Tensor, dt: torch.Tensor, lengths: torch.Tensor, s_curr: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self._encode(x=x, dt=dt, lengths=lengths)
        s_embed = self.state_emb(s_curr)
        feat = torch.cat([z, s_embed], dim=-1)
        logits = self.trans_head(feat)
        return {"logits": logits, "tau_params": None}


class NaiveODEBaseline:
    """B3 wrapper with fit/predict APIs (no dwell-time modeling)."""

    def __init__(self, input_dim: int, num_states: int, hidden_dim: int = 64, device: str = "cpu"):
        self.device = torch.device(device)
        self.input_dim = int(input_dim)
        self.num_states = int(num_states)
        self.hidden_dim = int(hidden_dim)
        self.model = NaiveODENet(input_dim=input_dim, num_states=num_states, hidden_dim=hidden_dim).to(self.device)

    def fit(
        self,
        train_dataset,
        val_dataset,
        epochs: int = 10,
        batch_size: int = 64,
        lr: float = 1e-3,
        num_workers: int = 0,
    ) -> None:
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
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        _train_loop(
            model=self.model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            epochs=epochs,
            device=self.device,
            has_tau_head=False,
            weight_tau=0.0,
            tag="B3",
        )

    def predict_dataset(
        self,
        dataset,
        batch_size: int = 128,
        num_workers: int = 0,
        log_prefix: str = "B3",
        log_every_batches: int = 10,
        verbose: bool = False,
    ) -> Dict[str, np.ndarray]:
        return _predict_neural_model(
            model=self.model,
            dataset=dataset,
            device=self.device,
            batch_size=batch_size,
            has_tau_head=False,
            num_workers=num_workers,
            log_prefix=log_prefix,
            log_every_batches=log_every_batches,
            verbose=verbose,
        )

    def save_checkpoint(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "model_type": "NaiveODEBaseline",
            "input_dim": int(self.input_dim),
            "num_states": int(self.num_states),
            "hidden_dim": int(self.hidden_dim),
            "state_dict": self.model.state_dict(),
        }
        torch.save(payload, path)
        print(f"[B3] checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        if ckpt.get("model_type") != "NaiveODEBaseline":
            raise RuntimeError(f"[B3] invalid checkpoint type: {ckpt.get('model_type')}")
        if int(ckpt["input_dim"]) != self.input_dim or int(ckpt["num_states"]) != self.num_states:
            raise RuntimeError(
                f"[B3] shape mismatch: ckpt input_dim/num_states="
                f"{ckpt['input_dim']}/{ckpt['num_states']} current={self.input_dim}/{self.num_states}"
            )
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        print(f"[B3] checkpoint loaded: {path}")
