"""Offline checks for real modules with synthetic inputs and local tiny CLIP."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import tiny_clip

from mld.models.architectures.mld_style_encoder_test import StyleClassification
from mld.models.architectures.mld_vae import MldVae
from mld.models.architectures.twostream_denoiser import MldDenoiser
from mld.training.cli import parse_args
from mld.training.data import Motions, collate, statistics
from mld.training.engine import run
from mld.training.models import contrastive_loss, load_content, load_style


def test_motion_batch_and_caption_segments(data):
    human, style = data
    stats = statistics(human)
    (human / "texts" / "b.txt").write_text("walk#tokens#0.2#2.2\n")
    dataset = Motions(human, stats, human=True)
    assert len(dataset[1][0]) == 40
    dataset = Motions(style, stats, classes=47, split="test")
    motion, lengths, texts, labels = collate([dataset[0], dataset[1]])
    assert motion.device.type == "cpu" and motion.dtype == torch.float32
    assert motion.shape == (2, 48, 263) and lengths == [40, 48]
    assert not motion[0, 40:].any()
    assert texts == ["Angry", "Happy"] and labels.tolist() == [0, 1]


def test_invalid_data(data):
    human, style = data
    np.save(style / "new_joint_vecs/a.npy", np.zeros((40, 22)))
    with pytest.raises(ValueError, match="263"):
        Motions(style, statistics(human))
    np.save(human / "Std.npy", np.zeros(263))
    with pytest.raises(ValueError, match="positive"):
        statistics(human)


def test_duplicate_styles_are_positives():
    labels = torch.tensor([0, 0, 1])
    embeddings = torch.eye(2)[labels]
    good = contrastive_loss(embeddings, embeddings, labels)
    assert torch.isfinite(good)
    assert good < contrastive_loss(embeddings, embeddings.flip(0), labels)


def test_zero_control_matches_vanilla_and_base_is_frozen():
    base = MldDenoiser(controlled=False).eval()
    net = MldDenoiser()
    with pytest.raises(ValueError, match="Missing"):
        load_content(net, {})
    load_content(net, {"denoiser." + k: v for k, v in base.state_dict().items()})
    net.freeze_content()
    net.train()
    assert (
        not net.encoder.input_blocks.training
        and net.encoder.style_input_blocks.training
    )
    args = (torch.randn(2, 1, 256), torch.tensor([1, 2]), torch.randn(2, 1, 768))
    output = net(*args, reference=torch.randn(2, 44, 263), lengths=[40, 44])[0]
    torch.testing.assert_close(output, base(*args)[0])
    output.square().sum().backward()
    assert all(p.requires_grad == (p.grad is not None) for p in net.parameters())
    assert net.encoder.zero_convs_enc_s[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("task", ["classifier", "adaptor", "mld", "mulsmo"])
def test_train_and_resume(data, tmp_path, task):
    human, style = data
    out = tmp_path / task
    last = out / "last.pt"
    args = [
        "--human-root",
        str(human),
        "--style-root",
        str(style),
        "--batch-size",
        "2",
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--output",
        str(out),
    ]
    if task == "classifier":
        args += ["--validate"]
    else:
        tiny_clip(tmp_path / "clip", 512 if task == "adaptor" else 768)
        args += ["--clip", str(tmp_path / "clip")]
    if task in ("mulsmo", "mld"):
        vae = MldVae(
            SimpleNamespace(MLP_DIST=False, PE_TYPE="mld"), 263, arch="encoder_decoder"
        )
        base = torch.nn.ModuleDict(
            {"vae": vae, "denoiser": MldDenoiser(controlled=False)}
        )
        torch.save({"state_dict": base.state_dict()}, tmp_path / "base.pt")
        del base, vae
        args += ["--mld", str(tmp_path / "base.pt")]
    if task in ("adaptor", "mulsmo"):
        torch.save(StyleClassification(100).state_dict(), tmp_path / "style.pt")
        args += ["--style-encoder", str(tmp_path / "style.pt")]

    run(parse_args(task, args))
    run(parse_args(task, args + ["--resume", str(last), "--epochs", "2"]))
    saved = torch.load(last, map_location="cpu", weights_only=True)
    assert saved["epoch"] == 2
    assert all(
        item["step"].item() == 2 for item in saved["optimizer"]["state"].values()
    )
    assert not any(k.startswith("text.") for k in saved["state_dict"])
    if task == "classifier":
        load_style(StyleClassification(47), last)
    if task == "adaptor":
        assert all(k.startswith("textproj.") for k in saved["state_dict"])


def test_cli_rejects_invalid_settings():
    with pytest.raises(SystemExit):
        parse_args("adaptor", ["--batch-size", "1"])
    with pytest.raises(SystemExit):
        parse_args("mulsmo", ["--mask-ratio", "1.5"])


def test_vae_reconstruction_masks_padding():
    vae = MldVae(
        SimpleNamespace(MLP_DIST=False, PE_TYPE="mld"), 263, arch="encoder_decoder"
    ).eval()
    motions = torch.randn(2, 48, 263)
    with torch.no_grad():
        decoded, z, _ = vae(motions, [40, 48])
    assert z.shape == (1, 2, 256)
    assert decoded.shape == motions.shape and torch.isfinite(decoded).all()
    assert not decoded[0, 40:].any()


def test_existing_run_is_protected(tmp_path):
    previous = tmp_path / "last.pt"
    previous.write_bytes(b"existing run")
    with pytest.raises(FileExistsError):
        run(parse_args("classifier", ["--output", str(tmp_path)]))
    assert previous.read_bytes() == b"existing run"
