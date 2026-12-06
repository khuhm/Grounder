#!/usr/bin/env python3
"""Preprocess ReXGrounding CT volumes and optional finding masks."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import blosc2
import nibabel as nib
import numpy as np
from skimage.transform import resize
from tqdm import tqdm


TARGET_SPACING_ZYX = np.array([1.0, 0.697265625, 0.697265625])
CLIP_MIN = -1000.0
CLIP_MAX = 197.0
NORM_MEAN = -549.860595703125
NORM_STD = 313.2720642089844


def finding_map(dataset_json: Path) -> dict[str, list[int]]:
    with dataset_json.open(encoding="utf-8") as handle:
        dataset = json.load(handle)
    result = {}
    for cases in dataset.values():
        if not isinstance(cases, list):
            continue
        for case in cases:
            stem = case["name"].removesuffix(".nii.gz")
            result[stem] = sorted(int(key) for key in case.get("findings", {"0": ""}))
    return result


def metadata_for(
    case_name: str,
    finding_index: int,
    original_shape: tuple[int, ...],
    new_shape: list[int],
    original_spacing: np.ndarray,
    affine: np.ndarray,
    sampled_coords: np.ndarray | None,
) -> dict:
    return {
        "base_case_name": case_name,
        "finding_index": finding_index,
        "original_shape_zyx": list(original_shape),
        "resampled_shape_zyx": list(new_shape),
        "original_spacing_zyx": original_spacing.tolist(),
        "target_spacing_zyx": TARGET_SPACING_ZYX.tolist(),
        "affine": affine,
        "normalization": {
            "clip_min": CLIP_MIN,
            "clip_max": CLIP_MAX,
            "mean": NORM_MEAN,
            "std": NORM_STD,
        },
        "class_locations": {} if sampled_coords is None else {1: sampled_coords},
    }


def process_case(task: tuple[str, Path, Path, list[int]]) -> tuple[str, bool, str | None]:
    case_name, input_split, output_split, indices = task
    try:
        image_path = input_split / "images" / f"{case_name}.nii.gz"
        mask_path = input_split / "segmentations" / f"{case_name}.nii.gz"
        image_nifti = nib.load(image_path)
        image_zyx = image_nifti.get_fdata().transpose(2, 1, 0)
        spacing_xyz = image_nifti.header.get_zooms()[:3]
        spacing_zyx = np.array(spacing_xyz[::-1])
        new_shape = np.round(
            np.asarray(image_zyx.shape) * spacing_zyx / TARGET_SPACING_ZYX
        ).astype(int).tolist()

        image_resampled = resize(
            image_zyx,
            new_shape,
            order=3,
            mode="edge",
            preserve_range=True,
            anti_aliasing=False,
        )
        image_resampled = np.clip(image_resampled, CLIP_MIN, CLIP_MAX)
        image_resampled = (image_resampled - NORM_MEAN) / NORM_STD
        image_final = image_resampled[None].astype(np.float32)
        output_split.mkdir(parents=True, exist_ok=True)
        blosc2.asarray(image_final, urlpath=output_split / f"{case_name}.b2nd", mode="w")

        if mask_path.is_file():
            raw = nib.load(mask_path).get_fdata()
            if raw.ndim != 4 or raw.shape[0] >= raw.shape[-1]:
                raise ValueError(f"Expected finding-first mask (F,X,Y,Z), got {raw.shape}")
            masks = raw.transpose(0, 3, 2, 1)
            indices = list(range(masks.shape[0]))
        else:
            masks = None

        for finding_index in indices:
            sampled = None
            if masks is not None:
                binary = (masks[finding_index] > 0).astype(np.float32)
                resampled = resize(
                    binary,
                    new_shape,
                    order=0,
                    mode="edge",
                    preserve_range=True,
                    anti_aliasing=False,
                )
                segmentation = resampled[None].astype(np.int16)
                coords = np.argwhere(segmentation == 1)
                if len(coords):
                    target_count = max(min(10_000, len(coords)), int(np.ceil(len(coords) * 0.01)))
                    seed_text = f"{case_name}_{finding_index:02d}"
                    seed = int(hashlib.md5(seed_text.encode()).hexdigest(), 16) % (2**32 - 1)
                    rng = np.random.default_rng(seed)
                    sampled = coords[rng.choice(len(coords), size=target_count, replace=False)]
                else:
                    sampled = np.array([])
                blosc2.asarray(
                    segmentation,
                    urlpath=output_split / f"{case_name}_{finding_index:02d}_seg.b2nd",
                    mode="w",
                )

            record = metadata_for(
                case_name,
                finding_index,
                image_zyx.shape,
                new_shape,
                spacing_zyx,
                image_nifti.affine,
                sampled,
            )
            with (output_split / f"{case_name}_{finding_index:02d}.pkl").open("wb") as handle:
                pickle.dump(record, handle)
        return case_name, True, None
    except Exception as error:
        return case_name, False, str(error)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    case_findings = finding_map(args.dataset_json)
    tasks = []
    for split in args.splits:
        input_split = args.raw_root / split
        output_split = args.output_root / split
        for image_path in sorted((input_split / "images").glob("*.nii.gz")):
            case_name = image_path.name.removesuffix(".nii.gz")
            tasks.append((case_name, input_split, output_split, case_findings.get(case_name, [0])))

    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_case, task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Preprocessing"):
            name, success, message = future.result()
            if not success:
                errors.append((name, message))
    if errors:
        details = "\n".join(f"{name}: {message}" for name, message in errors[:20])
        raise RuntimeError(f"{len(errors)} case(s) failed:\n{details}")
    print(f"Preprocessed {len(tasks)} case(s) into {args.output_root}")


if __name__ == "__main__":
    main()
