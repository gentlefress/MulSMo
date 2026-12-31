"""File-backed HumanML3D and 100STYLE datasets. Workers return CPU tensors only."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def statistics(root):
    mean, std = (
        np.load(Path(root) / f"{name}.npy").astype(np.float32)
        for name in ("Mean", "Std")
    )
    if mean.shape != (263,) or std.shape != (263,):
        raise ValueError(f"Expected 263-dimensional Mean.npy and Std.npy in {root}")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError(f"Invalid statistics in {root}. Std must be positive.")
    return mean, std


def read_labels(path, classes):
    mapping = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, name, label, *_ = line.split()
        label = int(label)
        if not 0 <= label < classes:
            raise ValueError(
                f"{path}: {key} has label {label}, expected 0..{classes - 1}"
            )
        mapping[key] = (name.split("_")[0], label)
    return mapping


def captions(path, frames):
    """Group captions for the same interval. HumanML3D timestamps use seconds."""
    spans = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split("#")
        if not fields[0].strip():
            continue
        start, end = 0, frames
        if len(fields) >= 4:
            a, b = (float(x or 0) for x in fields[2:4])
            if np.isfinite([a, b]).all() and (a or b):
                start, end = max(0, int(a * 20)), min(frames, int(b * 20))
        spans.setdefault((start, end), []).append(fields[0].strip())
    if not spans:
        raise ValueError(f"No captions in {path}")
    return spans


class Motions(Dataset):
    def __init__(self, root, stats, *, human=False, classes=None, split="train"):
        root = Path(root)
        self.mean, self.std = stats
        self.training = split == "train"
        self.samples = []
        if human:
            ids = root / f"{split}.txt"
        else:
            suffix = "Filter" if classes == 47 else "Full"
            ids = root / f"{split}_100STYLE_{suffix}.txt"
        if classes:
            name = (
                "100STYLE_name_filter_dict.txt"
                if classes == 47
                else "100STYLE_name_dict.txt"
            )
            labels = read_labels(root / name, classes)
        for key in ids.read_text(encoding="utf-8").split():
            path = root / "new_joint_vecs" / f"{key}.npy"
            array = np.load(path, mmap_mode="r")
            if array.ndim != 2 or array.shape[1] != 263:
                raise ValueError(f"{path}: expected [T, 263], got {array.shape}")
            if len(array) < 40:
                continue
            label = -1
            if classes:
                if key not in labels:
                    raise ValueError(f"Missing label for {key} in {root / name}")
                word, label = labels[key]
                spans = {(0, len(array)): [word]}
            else:
                directory = "texts" if human else "text"
                spans = captions(root / directory / f"{key}.txt", len(array))
            for (start, end), texts in spans.items():
                if end - start >= 40:
                    self.samples.append((path, start, end, texts, label))
        if not self.samples:
            raise ValueError(f"No valid motions of at least 40 frames in {ids}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, start, end, texts, label = self.samples[index]
        length = min(196, (end - start) // 4 * 4)
        if self.training:
            start = random.randint(start, end - length)
            text = random.choice(texts)
        else:
            start += (end - start - length) // 2
            text = texts[0]
        motion = np.load(path, mmap_mode="r")[start : start + length].astype(np.float32)
        motion = (motion - self.mean) / self.std
        if not np.isfinite(motion).all():
            raise ValueError(f"Non-finite motion in {path}")
        return torch.from_numpy(motion), text, label


def collate(rows):
    motions, texts, labels = zip(*rows)
    return (
        pad_sequence(motions, batch_first=True),
        list(map(len, motions)),
        list(texts),
        torch.tensor(labels),
    )


class PairedMotions(Dataset):
    """Draw an independent HumanML3D prior example per 100STYLE example."""

    def __init__(self, style, prior):
        self.style = style
        self.prior = prior

    def __len__(self):
        return len(self.style)

    def __getitem__(self, index):
        return self.style[index], self.prior[random.randrange(len(self.prior))]


def collate_pairs(rows):
    style, prior = zip(*rows)
    return collate(style), collate(prior)
