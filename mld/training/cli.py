"""Command line shared by the four training tasks."""

import argparse
import math
from pathlib import Path

import yaml


def parse_args(task, argv=None):
    parser = argparse.ArgumentParser(
        add_help=False,
        description=f"Train {task}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    if task == "mulsmo":
        parser.add_argument("--task", choices=["mulsmo", "mld"], default=task)
    else:
        parser.set_defaults(task=task)
    parser.add_argument("--cfg", help="experiment YAML")
    parser.add_argument("--cfg-assets", "--cfg_assets", default="configs/assets.yaml")
    parser.add_argument("--nodebug", action="store_true", help=argparse.SUPPRESS)
    opts, _ = parser.parse_known_args(argv)
    parser.add_argument(
        "-h", "--help", action="help", help="show this message and exit"
    )
    task = opts.task
    parser.description = f"Train {task}"
    default = "mld" if task == "mld" else "cmld"
    cfg = yaml.safe_load(
        Path(opts.cfg or f"configs/config_{default}_humanml3d.yaml").read_text()
    )
    assets = yaml.safe_load(Path(opts.cfg_assets).read_text())
    train = cfg["TRAIN"]
    defaults = {"classifier": (200, 128, 1e-4), "adaptor": (500, 128, 2e-4)}
    epochs, batch_size, lr = defaults.get(
        task, (train["END_EPOCH"], train["BATCH_SIZE"], float(train["OPTIM"]["LR"]))
    )
    parser.add_argument("--human-root", default=assets["DATASET"]["HUMANML3D"]["ROOT"])
    parser.add_argument("--style-root", default=assets["DATASET"]["STYLE_ROOT"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--epochs",
        type=int,
        default=epochs,
        help="total epochs, including completed epochs",
    )
    parser.add_argument(
        "--batch-size", "--batch_size", type=int, default=batch_size, help="per process"
    )
    parser.add_argument("--workers", type=int, default=train["NUM_WORKERS"])
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=f"outputs/{task}")
    parser.add_argument("--resume", help="path to last.pt from the same task")
    if task != "classifier":
        key = "style_clip_path" if task == "adaptor" else "clip_path"
        parser.add_argument(
            "--clip", default=assets["model"][key], help="HF model id or local path"
        )
    if task in ("mulsmo", "adaptor"):
        parser.add_argument("--style-encoder", default=train["PRETRAINED_STYLE"])
    if task in ("mulsmo", "mld"):
        parser.add_argument(
            "--mld",
            default=train["PRETRAINED_MLD" if task == "mulsmo" else "PRETRAINED_VAE"],
        )
        parser.add_argument(
            "--text-dropout", type=float, default=cfg["model"]["guidance_uncondp"]
        )
    if task == "mulsmo":
        parser.add_argument(
            "--mask-ratio", type=float, default=cfg["model"]["guidance_uncondp_style"]
        )
        parser.add_argument(
            "--prior-weight", type=float, default=cfg["LOSS"]["LAMBDA_PRIOR"]
        )
    else:
        parser.set_defaults(prior_weight=0, mask_ratio=0)
    if task == "classifier":
        parser.add_argument("--classes", type=int, choices=[47, 100], default=47)
        parser.add_argument(
            "--validate",
            action="store_true",
            help="evaluate the test split after each epoch",
        )
    args = parser.parse_args(argv)
    if (
        args.workers < 0
        or min(args.batch_size, args.epochs) < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        parser.error(
            "epochs, batch size and lr must be positive, workers must be nonnegative"
        )
    if not 0 <= args.mask_ratio <= 1 or not 0 <= getattr(args, "text_dropout", 0) <= 1:
        parser.error("mask ratio and text dropout must be between 0 and 1")
    if not math.isfinite(args.prior_weight) or args.prior_weight < 0:
        parser.error("prior weight must be nonnegative")
    if task == "adaptor" and args.batch_size < 2:
        parser.error("contrastive learning needs at least two examples per batch")
    return args


def main(task):
    args = parse_args(task)
    from .engine import run

    run(args)
