"""
train.py -- Full training pipeline for the Encoder-Free VLM.

Usage:
    # Sanity check only
    python train.py --sanity_only

    # Full training
    python train.py --epochs 5 --batch_size 8 --grad_accum_steps 8

    # Resume from checkpoint
    python train.py --resume /content/drive/MyDrive/checkpoints/step_3000.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

# Local imports
from model import EncoderFreeVLM
from utils import build_dataloaders, sanity_check_batch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def format_time(seconds: float) -> str:
    """Format seconds into H:MM:SS."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}"


def save_checkpoint(
    model: EncoderFreeVLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: GradScaler | None,
    step: int,
    epoch: int,
    loss: float,
    save_dir: Path,
    save_total_limit: int = 3,
) -> None:
    """Save a training checkpoint and prune old ones."""
    save_dir.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "step": step,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()

    path = save_dir / f"step_{step:07d}.pt"
    torch.save(ckpt, path)
    print(f"  [checkpoint] Saved -> {path}")

    # Prune old checkpoints
    all_ckpts = sorted(save_dir.glob("step_*.pt"), key=os.path.getmtime)
    while len(all_ckpts) > save_total_limit:
        oldest = all_ckpts.pop(0)
        oldest.unlink()
        print(f"  [checkpoint] Pruned -> {oldest}")


def load_checkpoint(
    path: str | Path,
    model: EncoderFreeVLM,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: GradScaler | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and return its metadata dict."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    print(f"[train] Resumed from {path} -- step {ckpt['step']}, epoch {ckpt['epoch']}")
    return ckpt


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace) -> None:
    # ------------------------------------------------------------------
    # Device & precision
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device}")
    if device.type == "cuda":
        print(f"[train] GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"[train] VRAM: "
            f"{torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB"
        )

    use_amp = args.amp and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print("[train] Building model ...")
    model = EncoderFreeVLM(gpt2_model_name=args.gpt2_model)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f"[train] Total params:     {total_params / 1e6:.1f} M")
    print(f"[train] Trainable params: {trainable_params / 1e6:.1f} M")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    print("[train] Building dataloaders ...")
    dataloaders = build_dataloaders(
        tokenizer=model.tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
    )
    train_loader = dataloaders["train"]
    val_loader = dataloaders["val"]

    # ------------------------------------------------------------------
    # Optimizer with differential learning rates
    # ------------------------------------------------------------------
    param_groups = model.param_groups(
        patch_lr=args.patch_lr,
        backbone_lr=args.backbone_lr,
    )
    optimizer = AdamW(
        param_groups,
        lr=args.backbone_lr,          # default (overridden by per-group LRs)
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )

    # ------------------------------------------------------------------
    # Scheduler: linear warmup -> cosine decay
    # ------------------------------------------------------------------
    steps_per_epoch = len(train_loader) // args.grad_accum_steps
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(total_steps * args.warmup_ratio)

    warmup = LinearLR(
        optimizer,
        start_factor=1e-3,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=args.min_lr,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )

    print(
        f"[train] Total steps: {total_steps}  |  Warmup: {warmup_steps}  |  "
        f"Grad accum: {args.grad_accum_steps}  |  "
        f"Effective BS: {args.batch_size * args.grad_accum_steps}"
    )

    # ------------------------------------------------------------------
    # Optional: resume from checkpoint
    # ------------------------------------------------------------------
    start_epoch = 0
    global_step = 0
    if args.resume:
        meta = load_checkpoint(args.resume, model, optimizer, scheduler, scaler)
        start_epoch = meta.get("epoch", 0)
        global_step = meta.get("step", 0)

    # ------------------------------------------------------------------
    # SANITY CHECK (before full training)
    # ------------------------------------------------------------------
    if not args.skip_sanity:
        print("[train] Running sanity check on 1 batch ...")
        sanity_batch = next(iter(train_loader))
        ok = sanity_check_batch(
            model, sanity_batch, device, num_steps=args.sanity_steps
        )
        if not ok and not args.force:
            print(
                "[train] Aborting -- sanity check failed. "
                "Use --force to override."
            )
            sys.exit(1)

    if args.sanity_only:
        print("[train] --sanity_only flag set; exiting.")
        return

    # ------------------------------------------------------------------
    # TensorBoard logging
    # ------------------------------------------------------------------
    writer = SummaryWriter(log_dir=args.log_dir)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    model.train()
    best_val_loss = float("inf")

    for epoch in range(start_epoch, args.epochs):
        epoch_loss = 0.0
        epoch_start = datetime.now()

        # ---- Accumulation buffer ----
        optimizer.zero_grad()
        accum_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            # Mixed-precision forward
            with autocast(enabled=use_amp):
                out = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    labels=labels,
                )
                loss: torch.Tensor = out["loss"]
                # Normalise by accumulation steps for correct gradient averaging
                loss = loss / args.grad_accum_steps

            # Backward
            scaler.scale(loss).backward()

            accum_loss += loss.item()

            # Gradient accumulation boundary
            if (batch_idx + 1) % args.grad_accum_steps == 0:
                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.max_grad_norm
                )

                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                step_loss = accum_loss * args.grad_accum_steps  # denormalise
                epoch_loss += step_loss
                accum_loss = 0.0

                # Logging
                current_lr = scheduler.get_last_lr()[0]
                writer.add_scalar("train/loss", step_loss, global_step)
                writer.add_scalar("train/lr", current_lr, global_step)

                if global_step % args.log_every == 0:
                    elapsed = (datetime.now() - epoch_start).total_seconds()
                    print(
                        f"  epoch {epoch+1:2d} | step {global_step:6d} | "
                        f"loss = {step_loss:.4f} | lr = {current_lr:.2e} | "
                        f"time = {format_time(elapsed)}"
                    )

                # Checkpointing
                if global_step % args.save_every == 0:
                    save_checkpoint(
                        model, optimizer, scheduler, scaler,
                        step=global_step, epoch=epoch, loss=step_loss,
                        save_dir=Path(args.checkpoint_dir),
                        save_total_limit=args.save_total_limit,
                    )

        # ---- End of epoch ----
        n_opt_steps = max(len(train_loader) // args.grad_accum_steps, 1)
        avg_epoch_loss = epoch_loss / n_opt_steps
        epoch_time = (datetime.now() - epoch_start).total_seconds()
        print(
            f"\n  === Epoch {epoch+1} completed ===\n"
            f"  Avg loss: {avg_epoch_loss:.4f}  |  "
            f"Time: {format_time(epoch_time)}\n"
        )

        # ---- Validation ----
        val_loss = validate(model, val_loader, device, use_amp)
        writer.add_scalar("val/loss", val_loss, global_step)
        print(f"  Val loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, scheduler, scaler,
                step=global_step, epoch=epoch + 1, loss=val_loss,
                save_dir=Path(args.checkpoint_dir) / "best",
                save_total_limit=1,
            )
            print(f"  [best] New best val loss: {val_loss:.4f}")

        # Cache the dataset to disk after the first epoch
        if epoch == 0 and args.cache_dir:
            print("[train] Caching preprocessed dataset to disk ...")
            # Access the underlying dataset through Subset
            underlying = train_loader.dataset
            if hasattr(underlying, "dataset"):
                underlying = underlying.dataset
            if hasattr(underlying, "save_cache"):
                underlying.save_cache()

    writer.close()
    print(f"\n[train] Training finished. Best val loss: {best_val_loss:.4f}")


# ---------------------------------------------------------------------------
# Validation loop
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(
    model: EncoderFreeVLM,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> float:
    """Run a validation pass and return the average loss."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            out = model(
                pixel_values=pixel_values, input_ids=input_ids, labels=labels
            )
            loss = out["loss"]

        if loss is not None:
            total_loss += loss.item()
            num_batches += 1

    model.train()
    return total_loss / max(num_batches, 1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Encoder-Free VLM Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- Model ----
    p.add_argument(
        "--gpt2_model", type=str, default="gpt2",
        help="HuggingFace GPT-2 model identifier.",
    )

    # ---- Data ----
    p.add_argument(
        "--batch_size", type=int, default=8,
        help="Per-GPU batch size.",
    )
    p.add_argument(
        "--num_workers", type=int, default=4,
        help="DataLoader worker processes.",
    )
    p.add_argument(
        "--cache_dir", type=str, default=None,
        help="Directory for caching preprocessed tensors "
             "(e.g. /content/drive/MyDrive/cache/).",
    )

    # ---- Optimisation ----
    p.add_argument(
        "--patch_lr", type=float, default=3e-4,
        help="Learning rate for patch_embed + image pos embed.",
    )
    p.add_argument(
        "--backbone_lr", type=float, default=1e-4,
        help="Learning rate for GPT-2 backbone.",
    )
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument(
        "--grad_accum_steps", type=int, default=8,
        help="Gradient accumulation steps "
             "(effective batch = batch_size x grad_accum_steps).",
    )
    p.add_argument(
        "--max_grad_norm", type=float, default=1.0,
        help="Max norm for gradient clipping.",
    )
    p.add_argument(
        "--min_lr", type=float, default=1e-6,
        help="Minimum LR for cosine schedule.",
    )
    p.add_argument(
        "--warmup_ratio", type=float, default=0.03,
        help="Fraction of total steps used for linear warmup.",
    )

    # ---- Training loop ----
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument(
        "--amp", action="store_true", default=True,
        help="Use automatic mixed precision (default: True).",
    )
    p.add_argument(
        "--no_amp", dest="amp", action="store_false",
        help="Disable AMP.",
    )

    # ---- Checkpointing ----
    p.add_argument(
        "--checkpoint_dir", type=str,
        default="/content/drive/MyDrive/checkpoints",
        help="Directory to save checkpoints.",
    )
    p.add_argument(
        "--save_every", type=int, default=1000,
        help="Save checkpoint every N steps.",
    )
    p.add_argument(
        "--save_total_limit", type=int, default=3,
        help="Keep only the N most recent checkpoints.",
    )
    p.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from.",
    )

    # ---- Logging ----
    p.add_argument(
        "--log_every", type=int, default=50,
        help="Log training metrics every N steps.",
    )
    p.add_argument(
        "--log_dir", type=str, default="./logs",
        help="TensorBoard log directory.",
    )

    # ---- Sanity check ----
    p.add_argument(
        "--sanity_only", action="store_true",
        help="Run only the sanity check, then exit.",
    )
    p.add_argument(
        "--skip_sanity", action="store_true",
        help="Skip the pre-training sanity check.",
    )
    p.add_argument(
        "--sanity_steps", type=int, default=50,
        help="Number of overfitting steps for sanity check.",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Continue training even if sanity check fails.",
    )

    return p.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = parse_args()
    train(args)
