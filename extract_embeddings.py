#!/usr/bin/env python3
"""Extract Qwen3-Embedding-4B global finding embeddings."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


MODEL_ID = "Qwen/Qwen3-Embedding-4B"
TASK_INSTRUCTION = (
    "Given an anatomical term query, retrieve the precise anatomical entity "
    "and location it represents"
)


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask[:, -1].sum() == attention_mask.shape[0]:
        return hidden[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[rows, sequence_lengths]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.dataset_json.open(encoding="utf-8") as handle:
        dataset = json.load(handle)

    items = []
    for split in args.splits:
        for case in dataset.get(split, []):
            case_name = case["name"].removesuffix(".nii.gz")
            destination = args.output_dir / f"{case_name}.pt"
            if destination.exists() and not args.overwrite:
                continue
            for finding_index, finding in case["findings"].items():
                query = f"Instruct: {TASK_INSTRUCTION}\nQuery:{finding}"
                items.append((case_name, finding_index, query))

    if not items:
        print("All requested embedding files already exist.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, padding_side="left")
    model = AutoModel.from_pretrained(args.model_id).to(args.device).eval()
    by_case: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    with torch.inference_mode():
        for begin in tqdm(range(0, len(items), args.batch_size), desc="Embedding findings"):
            batch = items[begin : begin + args.batch_size]
            encoded = tokenizer(
                [item[2] for item in batch],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(args.device) for key, value in encoded.items()}
            outputs = model(**encoded)
            pooled = last_token_pool(outputs.last_hidden_state, encoded["attention_mask"])
            for row, (case_name, finding_index, _) in enumerate(batch):
                by_case[case_name][finding_index] = pooled[row].cpu().float().clone()

    for case_name, embeddings in tqdm(by_case.items(), desc="Saving cases"):
        torch.save(embeddings, args.output_dir / f"{case_name}.pt")
    print(f"Wrote embeddings for {len(by_case)} case(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
