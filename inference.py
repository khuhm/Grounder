#!/usr/bin/env python3
"""Run single-checkpoint Grounder inference and write challenge-format masks."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import blosc2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from model import GroundingResEncUNet3D, build_grounder


DEFAULT_PATCH_SIZE = (256, 416, 416)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> None:
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    state = payload.get("model_state_dict", payload)
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {result}")


def gaussian_window(patch_size: tuple[int, int, int]) -> torch.Tensor:
    axes = [torch.arange(size, dtype=torch.float32) for size in patch_size]
    centers = [(size - 1) / 2 for size in patch_size]
    sigmas = [size * 0.125 for size in patch_size]
    windows = [
        torch.exp(-((axis - center) ** 2) / (2 * sigma**2))
        for axis, center, sigma in zip(axes, centers, sigmas)
    ]
    return windows[0][:, None, None] * windows[1][None, :, None] * windows[2][None, None, :]


def window_steps(image_size: int, patch_size: int) -> list[int]:
    stride = patch_size // 2
    steps = list(range(0, image_size - patch_size + 1, stride))
    if steps[-1] != image_size - patch_size:
        steps.append(image_size - patch_size)
    return steps


def encode_image(model: GroundingResEncUNet3D, image: torch.Tensor):
    if model.enc_cond_stages or model.scale_down or model.project_bottleneck:
        raise RuntimeError("This checkpoint configuration is not encoder-cache safe")
    skips = []
    output = image
    for encoder in model.encoder:
        output = encoder(output)
        skips.append(output)
    return skips[-1], tuple(skips[:-1])


def decode_prompts(
    model: GroundingResEncUNet3D,
    bottleneck: torch.Tensor,
    skips: tuple[torch.Tensor, ...],
    text: torch.Tensor,
) -> torch.Tensor:
    batch_size = text.shape[0]
    output = bottleneck.expand(batch_size, -1, -1, -1, -1)
    local_skips = [value.expand(batch_size, -1, -1, -1, -1) for value in skips]
    segmentations = []
    stages = len(model.decoder)
    for index, decoder in enumerate(model.decoder):
        output = decoder(output, local_skips.pop(), text, None, None)
        level = stages - 1 - index
        if str(level) in model.grounding_heads:
            segmentations.append(model.grounding_heads[str(level)](output, text))
    return segmentations[::-1][0]


def load_embeddings(case: dict, embeddings_dir: Path) -> tuple[torch.Tensor, list[int]]:
    stem = case["name"].removesuffix(".nii.gz")
    payload = torch.load(
        embeddings_dir / f"{stem}.pt", map_location="cpu", weights_only=True
    )
    indices = sorted(int(key) for key in case["findings"])
    values = []
    for index in indices:
        key = str(index) if str(index) in payload else index
        values.append(payload[key].float())
    embeddings = torch.stack(values)
    if embeddings.ndim != 2 or embeddings.shape[1] != 2560:
        raise ValueError(f"Expected [findings, 2560] embeddings for {stem}, got {embeddings.shape}")
    return embeddings, indices


def original_shape(preprocessed_dir: Path, stem: str) -> tuple[int, int, int]:
    metadata_paths = sorted(preprocessed_dir.glob(f"{stem}_*.pkl"))
    if not metadata_paths:
        raise FileNotFoundError(f"No preprocessing metadata found for {stem}")
    with metadata_paths[0].open("rb") as handle:
        metadata = pickle.load(handle)
    return tuple(map(int, metadata["original_shape_zyx"]))


def infer_case(
    model: GroundingResEncUNet3D,
    image_path: Path,
    embeddings: torch.Tensor,
    patch_size: tuple[int, int, int],
    output_shape: tuple[int, int, int],
    device: torch.device,
    prompt_batch: int,
) -> torch.Tensor:
    image = torch.from_numpy(blosc2.open(str(image_path))[:]).float()
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError(f"Unexpected preprocessed image shape: {tuple(image.shape)}")
    _, depth, height, width = image.shape
    padding = (
        0,
        max(0, patch_size[2] - width),
        0,
        max(0, patch_size[1] - height),
        0,
        max(0, patch_size[0] - depth),
    )
    if sum(padding):
        image = F.pad(image, padding, mode="constant", value=0.0)
    padded_shape = tuple(image.shape[1:])
    coordinates = [
        (z, y, x)
        for z in window_steps(padded_shape[0], patch_size[0])
        for y in window_steps(padded_shape[1], patch_size[1])
        for x in window_steps(padded_shape[2], patch_size[2])
    ]
    weight = gaussian_window(patch_size)
    numerator = torch.zeros((len(embeddings), *padded_shape), dtype=torch.float32)
    denominator = torch.zeros(padded_shape, dtype=torch.float32)
    embeddings = embeddings.to(device)

    for z, y, x in tqdm(coordinates, desc=image_path.stem, leave=False):
        patch = image[
            :, z : z + patch_size[0], y : y + patch_size[1], x : x + patch_size[2]
        ][None].to(device)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            bottleneck, skips = encode_image(model, patch)
            for begin in range(0, len(embeddings), prompt_batch):
                end = min(len(embeddings), begin + prompt_batch)
                logits = decode_prompts(model, bottleneck, skips, embeddings[begin:end])
                probabilities = torch.sigmoid(logits).float().cpu()[:, 0]
                numerator[begin:end, z : z + patch_size[0], y : y + patch_size[1], x : x + patch_size[2]] += probabilities * weight
        denominator[z : z + patch_size[0], y : y + patch_size[1], x : x + patch_size[2]] += weight

    probabilities = numerator / denominator.clamp_min(1e-8)
    probabilities = probabilities[:, :depth, :height, :width]
    restored = []
    for probability in probabilities:
        if tuple(probability.shape) != output_shape:
            probability = F.interpolate(
                probability[None, None],
                size=output_shape,
                mode="trilinear",
                align_corners=False,
            )[0, 0]
        restored.append(probability)
    return torch.stack(restored)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patch-size", nargs=3, type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--prompt-batch", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    with args.dataset_json.open(encoding="utf-8") as handle:
        cases = json.load(handle)[args.split]
    if args.limit is not None:
        cases = cases[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = build_grounder()
    load_checkpoint(model, args.checkpoint)
    model = model.to(device).eval()
    patch_size = tuple(args.patch_size)

    for case in tqdm(cases, desc="Cases"):
        stem = case["name"].removesuffix(".nii.gz")
        embeddings, _ = load_embeddings(case, args.embeddings_dir)
        shape_zyx = original_shape(args.preprocessed_dir, stem)
        probabilities = infer_case(
            model,
            args.preprocessed_dir / f"{stem}.b2nd",
            embeddings,
            patch_size,
            shape_zyx,
            device,
            args.prompt_batch,
        )
        # The original pipeline serialized probabilities as float16 before thresholding.
        probabilities = probabilities.numpy().astype(np.float16).astype(np.float32)
        masks_fxyz = (probabilities > args.threshold).astype(np.uint8).transpose(0, 3, 2, 1)
        destination = args.output_dir / case["name"]
        nib.save(nib.Nifti1Image(masks_fxyz, np.eye(4)), destination)
    print(f"Wrote {len(cases)} prediction file(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
