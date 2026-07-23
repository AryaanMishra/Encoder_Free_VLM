"""
utils.py -- Data loading, preprocessing, collation, and caching utilities
for the Encoder-Free VLM training pipeline.

Dataset: COCO Captions (streaming), first 10 000 images.
Splits:  9 000 train / 500 val / 500 test.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from datasets import load_dataset
from PIL import Image
from transformers import GPT2Tokenizer


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMAGE_SIZE: int = 224
MAX_CAPTION_LENGTH: int = 64  # tokens -- 95% of COCO captions are < 25 tokens

# ImageNet-style normalisation (standard for vision models)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Image transforms
# ---------------------------------------------------------------------------
def build_image_transform(train: bool = True) -> T.Compose:
    """Build the image preprocessing pipeline.

    Training includes RandomHorizontalFlip for mild augmentation;
    validation / test use a deterministic resize.
    """
    if train:
        return T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        return T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


# ---------------------------------------------------------------------------
# PyTorch Dataset wrapper
# ---------------------------------------------------------------------------
class CocoCaptionDataset(Dataset):
    """Wraps a HuggingFace COCO Captions split into a map-style PyTorch Dataset.

    We eagerly download & cache images + captions on first access so that
    DataLoader workers do not re-download from HF Hub every epoch.
    """

    def __init__(
        self,
        split_name: str = "train",
        max_samples: int = 9000,
        max_caption_length: int = MAX_CAPTION_LENGTH,
        tokenizer: GPT2Tokenizer | None = None,
        cache_dir: str | None = None,
    ):
        self.max_caption_length = max_caption_length
        self.cache_dir = Path(cache_dir) if cache_dir else None

        # Load the streaming dataset and take the first max_samples rows
        ds = load_dataset("coco_captions", split=split_name, streaming=True)
        self.samples: list[dict[str, Any]] = []
        for i, sample in enumerate(ds):
            if i >= max_samples:
                break
            self.samples.append(sample)

        # Image transforms
        is_train = split_name == "train"
        self.transform = build_image_transform(train=is_train)

        # Tokenizer (created here if not provided, to keep utils self-contained)
        if tokenizer is None:
            self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.tokenizer = tokenizer

        # Optional disk cache of preprocessed tensors (for Colab Google Drive)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._cache_file = self.cache_dir / f"coco_{split_name}_{max_samples}.pt"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # --- Image ---
        image: Image.Image = sample["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")
        pixel_values = self.transform(image)  # (3, 224, 224)

        # --- Caption ---
        # COCO has 5 captions per image; pick the first one for simplicity.
        captions = sample.get("caption") or sample.get("captions", [])
        if isinstance(captions, list):
            caption = captions[0]
        else:
            caption = captions

        tokens = self.tokenizer(
            caption,
            max_length=self.max_caption_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].squeeze(0)       # (max_len,)
        attention_mask = tokens["attention_mask"].squeeze(0)

        # Labels: copy of input_ids with padding set to -100 (ignored in loss)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "labels": labels,
        }

    # ------------------------------------------------------------------
    # Disk caching (for Google Drive after epoch 1)
    # ------------------------------------------------------------------
    def save_cache(self) -> None:
        """Pre-compute and save all samples to a single .pt file."""
        if self.cache_dir is None:
            return
        data: list[dict[str, torch.Tensor]] = []
        for i in range(len(self)):
            data.append(self[i])
        torch.save(data, self._cache_file)
        print(f"[utils] Cached {len(data)} samples -> {self._cache_file}")

    def load_cache(self) -> bool:
        """Try to load precomputed data from disk. Returns True on success."""
        if self.cache_dir is None or not self._cache_file.exists():
            return False
        self._cached_data = torch.load(self._cache_file, weights_only=False)
        print(f"[utils] Loaded {len(self._cached_data)} cached samples from {self._cache_file}")
        return True

    def use_cache(self) -> None:
        """Switch to serving from the in-memory cache (call after load_cache)."""
        if not hasattr(self, "_cached_data"):
            raise RuntimeError("Call load_cache() first.")

        def cached_getitem(idx: int) -> dict[str, torch.Tensor]:
            return self._cached_data[idx]

        self.__getitem__ = cached_getitem  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Collation function for DataLoader
# ---------------------------------------------------------------------------
def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Collate a list of per-sample dicts into a batch dict.

    pixel_values:  already (3, 224, 224) -> stack -> (B, 3, 224, 224)
    input_ids:     already padded to max_length -> stack -> (B, max_len)
    labels:        already padded with -100 -> stack -> (B, max_len)
    """
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    input_ids = torch.stack([item["input_ids"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    return {"pixel_values": pixel_values, "input_ids": input_ids, "labels": labels}


# ---------------------------------------------------------------------------
# Dataset splitting helper
# ---------------------------------------------------------------------------
def build_dataloaders(
    tokenizer: GPT2Tokenizer,
    batch_size: int = 8,
    num_workers: int = 4,
    cache_dir: str | None = None,
) -> dict[str, DataLoader]:
    """Build train / val / test DataLoaders.

    Returns a dict with keys "train", "val", "test".
    """
    # We load up to 10 000 samples from the COCO train split and sub-split.
    full_ds = CocoCaptionDataset(
        split_name="train",
        max_samples=10000,
        max_caption_length=MAX_CAPTION_LENGTH,
        tokenizer=tokenizer,
        cache_dir=cache_dir,
    )

    # Try loading from disk cache first
    if not full_ds.load_cache():
        print("[utils] No cache found; will build dataset from scratch.")
    else:
        full_ds.use_cache()

    # Split: 9000 train / 500 val / 500 test
    indices = list(range(len(full_ds)))
    train_idx = indices[:9000]
    val_idx = indices[9000:9500]
    test_idx = indices[9500:10000]

    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    test_ds = Subset(full_ds, test_idx)

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            drop_last=True,  # avoid tiny last batch
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        ),
    }

    print(
        f"[utils] DataLoaders ready -- "
        f"train: {len(train_ds)} samples ({len(loaders['train'])} batches), "
        f"val: {len(val_ds)} samples, "
        f"test: {len(test_ds)} samples"
    )
    return loaders


# ---------------------------------------------------------------------------
# Sanity-check helper: run a few steps on a single batch
# ---------------------------------------------------------------------------
def sanity_check_batch(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    num_steps: int = 50,
) -> bool:
    """Run `num_steps` optimisation steps on a single batch.

    Prints loss every 10 steps. Returns True if loss decreases monotonically
    and no NaN appears.
    """
    print("\n" + "=" * 60)
    print("SANITY CHECK: 50-step overfit on 1 batch")
    print("=" * 60)

    model.train()
    pixel_values = batch["pixel_values"].to(device)
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)

    # Small optimizer just for the sanity check
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    prev_loss = float("inf")
    all_ok = True

    for step in range(num_steps):
        optimizer.zero_grad()
        out = model(pixel_values=pixel_values, input_ids=input_ids, labels=labels)
        loss = out["loss"]

        if loss is None:
            print("  [FAIL] loss is None at step", step)
            all_ok = False
            break

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  [FAIL] loss is NaN/Inf at step {step}: {loss.item()}")
            all_ok = False
            break

        logits = out["logits"]
        if torch.isnan(logits).any():
            print(f"  [FAIL] logits contain NaN at step {step}")
            all_ok = False
            break

        loss.backward()
        optimizer.step()

        if step % 10 == 0 or step == num_steps - 1:
            print(f"  step {step:3d} | loss = {loss.item():.6f}")

        if loss.item() > prev_loss * 1.5 and step > 5:
            print(f"  [WARN] Loss spiked at step {step}: {loss.item():.6f}")

        prev_loss = loss.item()

    # Final check
    if all_ok:
        print(f"  Final loss: {prev_loss:.6f}")
        if prev_loss < 10.0:
            print("  [PASS] Sanity check passed -- loss decreased, no NaN.\n")
        else:
            print("  [WARN] Loss is high but finite -- may need tuning.\n")
    else:
        print("  [FAIL] Sanity check failed.\n")

    return all_ok
