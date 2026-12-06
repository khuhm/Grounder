# Grounder

Grounder is a text-conditioned 3D CT segmentation model for the ReXGroundingCT challenge. Given a chest CT volume and one or more externally supplied finding descriptions, it predicts one binary 3D mask per finding. It does not generate candidate findings; the candidate text must be supplied in `dataset.json` and embedded before inference.

The model uses a residual 3D encoder-decoder. A 2,560-dimensional text vector conditions decoder stages through residual FiLM, and an image-only grounding head produces the segmentation logit. This release includes one representative model checkpoint.

## Installation

Python 3.10 or newer and a CUDA-capable GPU are recommended for training and full-volume inference.

```bash
git clone https://github.com/khuhm/Grounder.git
cd Grounder
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The text encoder is [Qwen/Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B). Its weights are downloaded from the official Hugging Face repository when `extract_embeddings.py` first runs.

## Input data

The raw data layout is:

```text
data/
├── dataset.json
└── raw/
    ├── train/
    │   ├── images/<case>.nii.gz
    │   └── segmentations/<case>.nii.gz
    ├── val/
    │   ├── images/<case>.nii.gz
    │   └── segmentations/<case>.nii.gz
    └── test/
        └── images/<case>.nii.gz
```

Each image is a NIfTI volume in `(X, Y, Z)` order. A training or validation segmentation is finding-first `(F, X, Y, Z)`; every positive value is treated as foreground. `dataset.json` supplies the split, case name, and candidate finding text:

```json
{
  "test": [
    {
      "name": "case_001.nii.gz",
      "findings": {"0": "finding text", "1": "another finding"}
    }
  ]
}
```

Finding keys must be integer-like strings. Test cases do not require masks. No anatomical mask or separate detector output is consumed by the released configuration.

## Preprocessing

The implemented preprocessing resamples to `(1.0, 0.697265625, 0.697265625)` mm in `(Z, Y, X)`, clips HU values to `[-1000, 197]`, and normalizes with mean `-549.860595703125` and standard deviation `313.2720642089844`. Images and masks are stored as Blosc2 arrays, with per-finding pickle metadata used to restore the original grid.

```bash
python preprocess.py \
  --raw-root data/raw \
  --output-root data/preprocessed \
  --dataset-json data/dataset.json \
  --splits train val test \
  --workers 8
```

## Text embeddings

The extractor uses `Qwen/Qwen3-Embedding-4B`, left padding, a maximum length of 8,192 tokens, and last-token pooling. Each finding is encoded as:

```text
Instruct: Given an anatomical term query, retrieve the precise anatomical entity and location it represents
Query:<finding text>
```

The resulting float32 vector has 2,560 elements.

```bash
python extract_embeddings.py \
  --dataset-json data/dataset.json \
  --output-dir data/embeddings/qwen3_4b_voxtell \
  --splits train val test \
  --batch-size 64 \
  --max-length 8192 \
  --device cuda
```

## Training

The training entry point uses the released architecture, random patches, the implemented MONAI augmentation pipeline, residual FiLM conditioning, Dice plus binary cross-entropy loss, AdamW, bfloat16 autocast, and gradient clipping.

```bash
python train.py \
  --data-dir data/preprocessed \
  --embeddings-dir data/embeddings \
  --encoder-name qwen3_4b_voxtell \
  --output-dir runs/grounder \
  --train-split train \
  --val-split val \
  --patch-size 256 416 416 \
  --batch-size 2 \
  --workers 8 \
  --epochs 100 \
  --learning-rate 1e-4 \
  --device cuda
```

To enable the implemented positive text-sampling path, add `--text-augmentation-json /path/to/dataset_positive_findings.json --positive-augmentation-prob 0.5`. The JSON must contain the `positive_indices` mappings consumed by `CTGroundingDataset`.

## Checkpoint download and inference

Download the representative checkpoint and its configuration from [khuhm/Grounder](https://huggingface.co/khuhm/Grounder):

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('khuhm/Grounder', local_dir='checkpoints/Grounder')"
sha256sum -c checkpoints/Grounder/SHA256SUMS
```

Run single-model inference on preprocessed cases and precomputed candidate-finding embeddings:

```bash
python inference.py \
  --dataset-json data/dataset.json \
  --split test \
  --preprocessed-dir data/preprocessed/test \
  --embeddings-dir data/embeddings/qwen3_4b_voxtell \
  --checkpoint checkpoints/Grounder/grounder_checkpoint.pth \
  --output-dir predictions \
  --patch-size 256 416 416 \
  --prompt-batch 1 \
  --threshold 0.5 \
  --device cuda
```

Inference uses 50% sliding-window overlap, Gaussian blending with sigma scale `0.125`, sigmoid activation, trilinear restoration with `align_corners=False`, float16 probability serialization behavior, and a strict `> 0.5` threshold. Each output is a uint8 NIfTI named like its input, shaped `(F, X, Y, Z)`, with an identity affine. This thresholding and axis restoration are the required postprocessing and are performed by `inference.py`.

Checkpoint loading can be checked on CPU, but full-volume inference at the released patch size is intended for a high-memory GPU.

## License

Project-owned code and released weights are available under the [MIT License](LICENSE). External datasets and pretrained models remain subject to their own licenses and terms.
