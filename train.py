#!/usr/bin/env python3
"""Train the released Grounder architecture on preprocessed finding masks."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import CTGroundingDataset, grounding_collate_fn
from model import build_grounder


class BinarySoftDiceLoss(nn.Module):
    def __init__(self, smooth: float = 0.0, ignore_label: int = -1):
        super().__init__()
        self.smooth = smooth
        self.ignore_label = ignore_label

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim != logits.ndim:
            target = target.view(target.shape[0], 1, *target.shape[1:])
        valid = (target != self.ignore_label).to(logits.dtype)
        target = torch.where(valid.bool(), target.to(logits.dtype), torch.zeros_like(target, dtype=logits.dtype))
        probability = torch.sigmoid(logits)
        axes = tuple(range(2, logits.ndim))
        intersection = (probability * target * valid).sum(axes)
        prediction_sum = (probability * valid).sum(axes)
        target_sum = (target * valid).sum(axes)
        dice = (2 * intersection + self.smooth) / (
            prediction_sum + target_sum + self.smooth
        ).clamp_min(1e-8)
        return (1 - dice).mean()


class DiceBCELoss(nn.Module):
    def __init__(self, ignore_label: int = -1):
        super().__init__()
        self.ignore_label = ignore_label
        self.dice = BinarySoftDiceLoss(smooth=0.0, ignore_label=ignore_label)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim != logits.ndim:
            target = target.view(target.shape[0], 1, *target.shape[1:])
        valid = (target != self.ignore_label).to(logits.dtype)
        safe_target = torch.where(
            valid.bool(), target.to(logits.dtype), torch.zeros_like(target, dtype=logits.dtype)
        )
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, safe_target, reduction="none"
        )
        bce = (bce * valid).sum() / valid.sum().clamp_min(1.0)
        return bce + self.dice(logits, target)


def load_model_state(model: nn.Module, path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {result}")
    return payload if isinstance(payload, dict) else {}


def make_dataset(args: argparse.Namespace, split: str, training: bool) -> CTGroundingDataset:
    return CTGroundingDataset(
        data_dir=str(args.data_dir),
        embeddings_dir=str(args.embeddings_dir),
        text_encoder_name=args.encoder_name,
        split=split,
        patch_size=tuple(args.patch_size),
        oversample_prob=args.oversample_prob if training else 0.0,
        embedding_type="global",
        global_pool_loc="last_full",
        use_text_aug=training and args.text_augmentation_json is not None,
        pos_aug_prob=args.positive_augmentation_prob if training else 0.0,
        neg_aug_prob=0.0,
        json_data_path=(
            str(args.text_augmentation_json) if args.text_augmentation_json else None
        ),
        use_img_aug=training and args.image_augmentation,
        use_softlabel=False,
        center_crop=False,
        use_raw_text=False,
        use_categorical_embed=False,
        use_location_embed=False,
        use_lobe_mask=False,
        use_prev_stage=False,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    grad_norm: float,
) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in tqdm(loader, desc="Train" if training else "Validate", leave=False):
            image = batch["image"].to(device)
            target = batch["mask"].to(device)
            global_text = batch["global_text"].to(device)
            dense_text = (
                batch["dense_text"].to(device) if batch["dense_text"] is not None else None
            )
            attention_mask = (
                batch["attention_mask"].to(device)
                if batch["attention_mask"] is not None
                else None
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(
                    image,
                    global_text=global_text,
                    dense_text=dense_text,
                    attention_mask=attention_mask,
                )
                loss = criterion(logits, target)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_norm)
                optimizer.step()
            total += float(loss.detach())
    return total / max(1, len(loader))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder-name", default="qwen3_4b_voxtell")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--patch-size", nargs=3, type=int, default=[256, 416, 416])
    parser.add_argument("--oversample-prob", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-norm", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--image-augmentation", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--text-augmentation-json", type=Path)
    parser.add_argument("--positive-augmentation-prob", type=float, default=0.5)
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument("--resume", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    train_dataset = make_dataset(args, args.train_split, True)
    val_dataset = make_dataset(args, args.val_split, False)
    if train_dataset.get_text_dim() != 2560:
        raise ValueError("The released architecture requires 2,560-dimensional embeddings")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=grounding_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=grounding_collate_fn,
    )

    model = build_grounder().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    start_epoch = 1
    best_loss = float("inf")
    if args.init_weights:
        load_model_state(model, args.init_weights)
    if args.resume:
        payload = load_model_state(model, args.resume)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_loss = float(payload.get("best_val_loss", best_loss))

    criterion = DiceBCELoss(ignore_label=-1)
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = run_epoch(
            model, train_loader, criterion, device, optimizer, args.grad_norm
        )
        val_loss = run_epoch(model, val_loader, criterion, device, None, args.grad_norm)
        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": min(best_loss, val_loss),
        }
        torch.save(payload, args.output_dir / "latest_checkpoint.pth")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(payload, args.output_dir / "best_model.pth")
        print(
            f"Epoch {epoch}/{args.epochs}: train_loss={train_loss:.6f}, "
            f"val_loss={val_loss:.6f}"
        )


if __name__ == "__main__":
    main()
