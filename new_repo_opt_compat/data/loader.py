#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data loader for DC loose-split dataset with sequence-aware event contexts."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class DCLooseBundle:
    train: "TransitionSegmentDataset"
    val: "TransitionSegmentDataset"
    test_negative: "TransitionSegmentDataset"
    state_map: Dict[int, int]
    inv_state_map: Dict[int, int]
    feature_dim: int


class TransitionSegmentDataset(Dataset):
    """Transition-event dataset with variable-length segment inputs + sequence context."""

    def __init__(self, events: List[Dict], files: Optional[List[Dict]] = None, split_name: str = ""):
        self.events = events
        self.files = files or []
        self.split_name = split_name

    def __len__(self) -> int:
        return len(self.events)

    def __getitem__(self, idx: int) -> Dict:
        e = self.events[idx]
        return {
            "x": torch.tensor(e["x"], dtype=torch.float32),
            "dt": torch.tensor(e["dt"], dtype=torch.float32).unsqueeze(-1),
            "s_curr": torch.tensor(e["s_curr"], dtype=torch.long),
            "s_next": torch.tensor(e["s_next"], dtype=torch.long),
            "tau": torch.tensor(e["tau"], dtype=torch.float32),
            "is_negative": torch.tensor(e["is_negative"], dtype=torch.long),
            "length": torch.tensor(e["x"].shape[0], dtype=torch.long),
            "source_file": e["source_file"],
            "event_index": e["event_index"],
        }

    def clone_with_events(self, events: List[Dict], split_name: Optional[str] = None) -> "TransitionSegmentDataset":
        return TransitionSegmentDataset(
            events=events,
            files=self.files,
            split_name=self.split_name if split_name is None else split_name,
        )

    def get_event_context(self, idx: int, history_len: int) -> Dict:
        """Return sequence context tensors for one event.

        Uses event-level x/dt as the future segment (allowing synthetic perturbation),
        while history is read from source sequence file.
        """
        e = self.events[idx]
        file_idx = int(e["file_index"])
        file_rec = self.files[file_idx]

        seg_start = int(e["seg_start"])
        h_start = max(0, seg_start - max(0, int(history_len)))

        pre_x = file_rec["x"][h_start:seg_start]
        pre_y = file_rec["y"][h_start:seg_start]
        pre_dt = file_rec["dt"][h_start:seg_start]
        pre_states = file_rec["state"][h_start:seg_start]

        fut_x = np.asarray(e["x"], dtype=np.float32)
        fut_dt = np.asarray(e["dt"], dtype=np.float32)

        return {
            "pre_x": pre_x.astype(np.float32),
            "pre_y": pre_y.astype(np.float32),
            "pre_dt": pre_dt.astype(np.float32),
            "pre_states": pre_states.astype(np.int64),
            "fut_x": fut_x.astype(np.float32),
            "fut_dt": fut_dt.astype(np.float32),
            "s_curr": int(e["s_curr"]),
            "s_next": int(e["s_next"]),
            "tau": float(e["tau"]),
            "is_negative": int(e["is_negative"]),
            "source_file": e["source_file"],
            "event_index": int(e["event_index"]),
        }


def collate_transition_batch(samples: List[Dict]) -> Dict[str, torch.Tensor]:
    x_list = [s["x"] for s in samples]
    dt_list = [s["dt"] for s in samples]
    lengths = torch.tensor([int(s["length"].item()) for s in samples], dtype=torch.long)

    x_pad = torch.nn.utils.rnn.pad_sequence(x_list, batch_first=True, padding_value=0.0)
    dt_pad = torch.nn.utils.rnn.pad_sequence(dt_list, batch_first=True, padding_value=0.0)

    return {
        "x": x_pad,
        "dt": dt_pad,
        "lengths": lengths,
        "s_curr": torch.stack([s["s_curr"] for s in samples], dim=0),
        "s_next": torch.stack([s["s_next"] for s in samples], dim=0),
        "tau": torch.stack([s["tau"] for s in samples], dim=0),
        "is_negative": torch.stack([s["is_negative"] for s in samples], dim=0),
        "source_file": [s["source_file"] for s in samples],
        "event_index": torch.tensor([int(s["event_index"]) for s in samples], dtype=torch.long),
    }


def _discover_npz_files(split_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(split_dir, "**", "*.npz"), recursive=True))


def _compute_full_dt(t: np.ndarray) -> np.ndarray:
    if len(t) == 0:
        return np.zeros((0,), dtype=np.float32)
    if len(t) == 1:
        return np.array([1e-2], dtype=np.float32)
    dt = np.diff(t, prepend=t[0]).astype(np.float32)
    dt[0] = dt[1] if dt[1] > 0 else 1e-2
    dt[dt <= 0] = 1e-6
    return dt


def _load_split_raw(split_dir: str, use_sensor_2_to_9: bool = True) -> Tuple[List[Dict], List[Dict]]:
    paths = _discover_npz_files(split_dir)
    if not paths:
        raise RuntimeError(f"No .npz files found in {split_dir}")

    files: List[Dict] = []
    events: List[Dict] = []

    for fi, npz_path in enumerate(paths):
        arr = np.load(npz_path)
        t = arr["t"].astype(np.float32)
        sensors = arr["sensors"].astype(np.float32)
        state_raw = arr["state"].astype(np.int64)
        changed_idx = arr["changed_idx"].astype(np.int64)
        trans_from = arr["trans_from"].astype(np.int64)
        trans_to = arr["trans_to"].astype(np.int64)
        trans_neg = arr["trans_loose_neg_mask"].astype(bool)

        x = sensors[:, 1:] if use_sensor_2_to_9 else sensors
        y = sensors[:, :1]
        dt = _compute_full_dt(t)

        files.append(
            {
                "source_file": npz_path,
                "t": t,
                "x": x.astype(np.float32),
                "y": y.astype(np.float32),
                "dt": dt.astype(np.float32),
                "state_raw": state_raw.astype(np.int64),
            }
        )

        prev_idx = 0
        for ei in range(len(changed_idx)):
            # changed_idx marks the last index of the previous state segment.
            # Training dwell labels are built on transition position i where state[i] != state[i-1],
            # i.e., segment end is exclusive at (changed_idx + 1).
            end_exclusive = int(changed_idx[ei]) + 1
            if end_exclusive <= prev_idx or end_exclusive > x.shape[0]:
                continue

            x_seg = x[prev_idx:end_exclusive]
            dt_seg = dt[prev_idx:end_exclusive]
            if x_seg.shape[0] == 0:
                prev_idx = end_exclusive
                continue

            tau = float(np.sum(np.clip(dt_seg, 1e-6, None)))
            if tau <= 0:
                tau = 1e-6

            events.append(
                {
                    "x": x_seg.astype(np.float32),
                    "dt": np.clip(dt_seg, 1e-6, None).astype(np.float32),
                    "s_curr_raw": int(trans_from[ei]),
                    "s_next_raw": int(trans_to[ei]),
                    "tau": tau,
                    "is_negative": int(trans_neg[ei]),
                    "source_file": npz_path,
                    "file_index": fi,
                    "event_index": int(ei),
                    "seg_start": int(prev_idx),
                    "seg_end": int(end_exclusive),
                }
            )
            prev_idx = end_exclusive

    if not events:
        raise RuntimeError(f"No transition events extracted from {split_dir}")
    return files, events


def _build_state_map(train_events: List[Dict]) -> Dict[int, int]:
    states = set()
    for e in train_events:
        states.add(int(e["s_curr_raw"]))
        states.add(int(e["s_next_raw"]))
    return {s: i for i, s in enumerate(sorted(states))}


def _remap_events(events: List[Dict], state_map: Dict[int, int], drop_unknown: bool) -> Tuple[List[Dict], int]:
    remapped: List[Dict] = []
    dropped = 0
    for e in events:
        s_curr_raw = int(e["s_curr_raw"])
        s_next_raw = int(e["s_next_raw"])
        if s_curr_raw not in state_map or s_next_raw not in state_map:
            if drop_unknown:
                dropped += 1
                continue
            raise RuntimeError(
                f"Unknown state in event: ({s_curr_raw} -> {s_next_raw}). "
                f"Train state map size={len(state_map)}"
            )

        e2 = dict(e)
        e2["s_curr"] = int(state_map[s_curr_raw])
        e2["s_next"] = int(state_map[s_next_raw])
        remapped.append(e2)

    return remapped, dropped


def _remap_file_states(files: List[Dict], state_map: Dict[int, int]) -> int:
    unknown_total = 0
    for fr in files:
        raw = fr["state_raw"]
        mapped = np.zeros_like(raw, dtype=np.int64)
        for i, s in enumerate(raw.tolist()):
            if int(s) in state_map:
                mapped[i] = int(state_map[int(s)])
            else:
                mapped[i] = 0
                unknown_total += 1
        fr["state"] = mapped
    return unknown_total


def load_dc_loose_bundle(
    root_dir: str,
    use_sensor_2_to_9: bool = True,
    drop_unknown_in_eval: bool = True,
) -> DCLooseBundle:
    """Load train/val/test_negative events from DC loose-split dataset."""
    train_dir = os.path.join(root_dir, "train")
    val_dir = os.path.join(root_dir, "val")
    test_neg_dir = os.path.join(root_dir, "test_negative")

    train_files, train_events_raw = _load_split_raw(train_dir, use_sensor_2_to_9=use_sensor_2_to_9)
    val_files, val_events_raw = _load_split_raw(val_dir, use_sensor_2_to_9=use_sensor_2_to_9)
    test_files, test_events_raw = _load_split_raw(test_neg_dir, use_sensor_2_to_9=use_sensor_2_to_9)

    state_map = _build_state_map(train_events_raw)
    inv_state_map = {v: k for k, v in state_map.items()}

    train_events, train_drop = _remap_events(train_events_raw, state_map, drop_unknown=False)
    val_events, val_drop = _remap_events(val_events_raw, state_map, drop_unknown=drop_unknown_in_eval)
    test_events, test_drop = _remap_events(test_events_raw, state_map, drop_unknown=drop_unknown_in_eval)

    if train_drop > 0:
        raise RuntimeError("Unexpected dropped events in train split")

    unk_train = _remap_file_states(train_files, state_map)
    unk_val = _remap_file_states(val_files, state_map)
    unk_test = _remap_file_states(test_files, state_map)

    feature_dim = int(train_events[0]["x"].shape[-1])

    print(
        "[loader] events: "
        f"train={len(train_events)}, val={len(val_events)}(drop={val_drop}), "
        f"test_negative={len(test_events)}(drop={test_drop}), states={len(state_map)}, "
        f"feature_dim={feature_dim}"
    )
    if (unk_train + unk_val + unk_test) > 0:
        print(
            "[loader] warning: unknown raw states remapped to 0 in file-level sequences: "
            f"train={unk_train}, val={unk_val}, test_negative={unk_test}"
        )

    return DCLooseBundle(
        train=TransitionSegmentDataset(train_events, files=train_files, split_name="train"),
        val=TransitionSegmentDataset(val_events, files=val_files, split_name="val"),
        test_negative=TransitionSegmentDataset(test_events, files=test_files, split_name="test_negative"),
        state_map=state_map,
        inv_state_map=inv_state_map,
        feature_dim=feature_dim,
    )
