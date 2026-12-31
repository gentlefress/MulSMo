from pathlib import Path

import numpy as np
import pytest
import torch


def build_data(root):
    human = root / "HumanML3D"
    style = root / "100STYLE"
    rng = np.random.default_rng(123)
    for dataset, folder in [(style, "text"), (human, "texts")]:
        (dataset / "new_joint_vecs").mkdir(parents=True, exist_ok=True)
        (dataset / folder).mkdir(exist_ok=True)
        for key, length in [("a", 40), ("b", 48)]:
            np.save(
                dataset / "new_joint_vecs" / f"{key}.npy",
                rng.normal(size=(length, 263)),
            )
            (dataset / folder / f"{key}.txt").write_text("a person walks#tokens#0#0\n")
    np.save(human / "Mean.npy", np.zeros(263))
    np.save(human / "Std.npy", np.ones(263))
    (human / "train.txt").write_text("a\nb\n")
    for suffix, name in [("Full", "name"), ("Filter", "name_filter")]:
        for split in ("train", "test"):
            (style / f"{split}_100STYLE_{suffix}.txt").write_text("a\nb\n")
        (style / f"100STYLE_{name}_dict.txt").write_text(
            "a Angry_walk 0\nb Happy_walk 1\n"
        )
    return human, style


def tiny_clip(path: Path, dimension):
    from transformers import CLIPTextConfig, CLIPTextModelWithProjection, CLIPTokenizer

    path.mkdir(parents=True, exist_ok=True)
    vocab = path / "vocab.json"
    vocab.write_text('{"<|startoftext|>": 0, "a": 1, "h": 2, "<|endoftext|>": 3}')
    merges = path / "merges.txt"
    merges.write_text("#version: 0.2\n")
    CLIPTokenizer(str(vocab), str(merges)).save_pretrained(path)
    config = CLIPTextConfig(
        vocab_size=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=1,
        projection_dim=dimension,
        bos_token_id=0,
        eos_token_id=3,
        pad_token_id=3,
    )
    CLIPTextModelWithProjection(config).save_pretrained(path)


@pytest.fixture
def data(tmp_path):
    return build_data(tmp_path)


@pytest.fixture(autouse=True, scope="session")
def cpu_threads():
    torch.set_num_threads(1)
