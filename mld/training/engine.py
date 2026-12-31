"""Single-process and torchrun training, with epoch-boundary checkpoints."""

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .data import Motions, PairedMotions, collate, collate_pairs, statistics
from .models import Adaptor, Classifier, Diffusion


def make_loader(args, rank, world):
    stats = statistics(args.human_root)
    test = None
    collator = collate
    if args.task == "mld":
        dataset = Motions(args.human_root, stats, human=True)
    elif args.task == "mulsmo":
        dataset = Motions(args.style_root, stats)
        if args.prior_weight:
            dataset = PairedMotions(
                dataset, Motions(args.human_root, stats, human=True)
            )
            collator = collate_pairs
    else:
        classes = 100 if args.task == "adaptor" else args.classes
        dataset = Motions(args.style_root, stats, classes=classes)
        if args.task == "classifier" and args.validate and rank == 0:
            test = DataLoader(
                Motions(args.style_root, stats, classes=classes, split="test"),
                batch_size=args.batch_size,
                collate_fn=collate,
            )
    sampler = DistributedSampler(dataset, world, rank, seed=args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collator,
        num_workers=args.workers,
        drop_last=args.task == "adaptor",
    )
    if not len(loader):
        raise ValueError(
            "No full contrastive batches. Reduce --batch-size or increase the training split."
        )
    return loader, test


def move(batch, device):
    if len(batch) == 2:
        return tuple(move(part, device) for part in batch)
    motion, lengths, texts, labels = batch
    return motion.to(device), lengths, texts, labels.to(device)


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for batch in loader:
        motion, lengths, _, labels = move(batch, device)
        logits = model.style_encoder(motion, lengths)
        correct += (logits.argmax(-1) == labels).sum().item()
    return correct / len(loader.dataset)


def checkpoint_modules(task):
    # Exclude external CLIP weights. Keep the VAE with vanilla MLD for reuse.
    return {
        "mld": ("vae", "denoiser"),
        "mulsmo": ("denoiser",),
        "classifier": ("style_encoder", "centers"),
        "adaptor": ("textproj",),
    }[task]


def save(path, model, optimizer, args, epoch):
    modules = checkpoint_modules(args.task)
    state = {
        f"{name}.{k}": v
        for name in modules
        for k, v in getattr(model, name).state_dict().items()
    }
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "state_dict": state,
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "args": vars(args),
        },
        temp,
    )
    temp.replace(path)


def resume(model, optimizer, args):
    if not args.resume:
        return 0
    saved = torch.load(args.resume, weights_only=True, map_location="cpu")
    for key in (
        "task",
        "classes",
        "clip",
        "mld",
        "style_encoder",
        "lr",
        "seed",
        "mask_ratio",
        "text_dropout",
        "prior_weight",
    ):
        if saved["args"].get(key) != vars(args).get(key):
            raise ValueError(f"Checkpoint and requested run disagree on {key}")
    for name in checkpoint_modules(args.task):
        prefix = name + "."
        getattr(model, name).load_state_dict(
            {
                k[len(prefix) :]: v
                for k, v in saved["state_dict"].items()
                if k.startswith(prefix)
            },
            strict=True,
        )
    optimizer.load_state_dict(saved["optimizer"])
    return saved["epoch"]


def train(args, rank, world, device):
    output = Path(args.output)
    if (output / "last.pt").exists() and (
        not args.resume or Path(args.resume).resolve() != (output / "last.pt").resolve()
    ):
        raise FileExistsError(
            f"{output}/last.pt exists. Use --resume or choose a new --output."
        )
    output.mkdir(parents=True, exist_ok=True)
    loader, test = make_loader(args, rank, world)
    torch.manual_seed(args.seed)
    if args.task == "classifier":
        model = Classifier(args.classes)
    elif args.task == "adaptor":
        model = Adaptor(args)
    else:
        model = Diffusion(args)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    start = resume(model, optimizer, args)
    if start >= args.epochs:
        raise ValueError(
            f"Already completed {start} epochs. Increase --epochs to continue."
        )
    network = (
        DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None
        )
        if world > 1
        else model
    )
    if rank == 0:
        print(
            f"{args.task} on {world} x {device} | {len(loader.dataset)} samples | "
            f"{sum(p.numel() for p in params):,} trainable parameters",
            flush=True,
        )

    for epoch in range(start, args.epochs):
        seed = args.seed + epoch * world + rank
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        loader.sampler.set_epoch(epoch)
        network.train()
        totals = torch.zeros(2, device=device)
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = network(move(batch, device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            size = len(batch[0][0]) if args.prior_weight else len(batch[0])
            totals[0] += loss.detach() * size
            totals[1] += size
        if world > 1:
            dist.all_reduce(totals)
        if rank == 0:
            metrics = f"epoch {epoch + 1}/{args.epochs} | loss {(totals[0] / totals[1]).item():.6f}"
            if test is not None:
                metrics += f" | accuracy {accuracy(model, test, device):.2%}"
            save(output / "last.pt", model, optimizer, args, epoch + 1)
            print(metrics, flush=True)
        if world > 1:
            dist.barrier()


def run(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    )
    device = torch.device("cpu")
    if cuda:
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group(backend="nccl" if cuda else "gloo")
    try:
        train(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()
