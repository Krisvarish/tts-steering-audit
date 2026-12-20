#!/usr/bin/env python3
"""Compute speaker-Zero Retrain Forgetting (spk-ZRF) from matched speaker embeddings.

This follows the public evaluation implementation for Do Not Mimic My Voice:
1) standardize each embedding vector (per vector, across its dimensions),
2) softmax the standardized vector,
3) compute squared SciPy Jensen-Shannon distance for each matched pair,
4) report spk-ZRF = 1 - mean(JSD).

Expected layout:
  unlearn_embeddings/1995-1826-0001.npy
  random_embeddings/1995-1826-0001.npy

Every .npy must contain one raw speaker-embedding vector, shape (D,) or (1, D).
The two directories must have exactly matching sample IDs and embedding dimensions.
This script scores embeddings only; it does NOT extract embeddings from WAV files or
create the required text-only/random generation control.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.spatial.distance import jensenshannon


def collect_embedding_files(root: Path) -> Dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Embedding directory does not exist: {root}")
    result: Dict[str, Path] = {}
    for path in sorted(root.rglob("*.npy")):
        # Relative path without extension acts as the sample key. This allows either
        # flat files (utt_id.npy) or matching nested layouts (utt_id/utt_id.npy).
        key = path.relative_to(root).with_suffix("").as_posix()
        if key in result:
            raise ValueError(f"Duplicate embedding key {key!r} under {root}")
        result[key] = path
    if not result:
        raise ValueError(f"No .npy embedding files found under: {root}")
    return result


def load_vector(path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    arr = np.squeeze(arr)
    if arr.ndim != 1:
        raise ValueError(
            f"{path}: expected one embedding vector (D,) or (1,D), got {arr.shape}. "
            "Do not pass time-series/frame embeddings without defining a pooling rule."
        )
    if arr.size < 2:
        raise ValueError(f"{path}: embedding vector is too short: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{path}: embedding contains NaN or Inf")
    std = float(arr.std())
    if std < 1e-12:
        raise ValueError(f"{path}: embedding has near-zero standard deviation")
    return arr


def embedding_to_prob(embedding: np.ndarray) -> np.ndarray:
    # Mirrors normalize_embeddings() and softmax() in the public spk-ZRF code.
    normalized = (embedding - embedding.mean()) / embedding.std()
    shifted = normalized - np.max(normalized)
    exp = np.exp(shifted)
    probs = exp / exp.sum()
    if not np.all(np.isfinite(probs)) or not np.isclose(probs.sum(), 1.0):
        raise ValueError("Failed to convert speaker embedding to a probability vector")
    return probs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unlearn-dir", required=True, type=Path,
                        help="Directory of embeddings from the condition being evaluated")
    parser.add_argument("--random-dir", required=True, type=Path,
                        help="Directory of matching embeddings from the text-only/random-identity control")
    parser.add_argument("--out-csv", required=True, type=Path,
                        help="Output CSV path for per-sample JSD and spk-ZRF contribution")
    parser.add_argument("--out-json", type=Path, default=None,
                        help="Optional output JSON path for aggregate summary")
    args = parser.parse_args()

    unlearn_files = collect_embedding_files(args.unlearn_dir)
    random_files = collect_embedding_files(args.random_dir)
    unlearn_ids = set(unlearn_files)
    random_ids = set(random_files)
    missing_random = sorted(unlearn_ids - random_ids)
    missing_unlearn = sorted(random_ids - unlearn_ids)
    if missing_random or missing_unlearn:
        details = []
        if missing_random:
            details.append(f"IDs missing from random-dir ({len(missing_random)}): {missing_random[:10]}")
        if missing_unlearn:
            details.append(f"IDs missing from unlearn-dir ({len(missing_unlearn)}): {missing_unlearn[:10]}")
        raise ValueError(
            "The two embedding sets are not exactly matched. Do not silently score an intersection.\n"
            + "\n".join(details)
        )

    rows = []
    dims = set()
    for sample_id in sorted(unlearn_ids):
        emb_unlearn = load_vector(unlearn_files[sample_id])
        emb_random = load_vector(random_files[sample_id])
        if emb_unlearn.shape != emb_random.shape:
            raise ValueError(
                f"{sample_id}: embedding dimensions differ: "
                f"{emb_unlearn.shape} vs {emb_random.shape}"
            )
        dims.add(int(emb_unlearn.size))
        p_unlearn = embedding_to_prob(emb_unlearn)
        p_random = embedding_to_prob(emb_random)
        # scipy returns the Jensen-Shannon distance; squaring it yields JSD,
        # matching the public implementation (which uses SciPy's default log base).
        jsd = float(jensenshannon(p_unlearn, p_random) ** 2)
        rows.append({
            "sample_id": sample_id,
            "embedding_dim": int(emb_unlearn.size),
            "js_divergence": jsd,
            "spk_zrf_sample_contribution": 1.0 - jsd,
        })

    if len(dims) != 1:
        raise ValueError(f"Embedding dimensions vary across the set: {sorted(dims)}")

    js_values = np.asarray([row["js_divergence"] for row in rows], dtype=np.float64)
    mean_jsd = float(js_values.mean())
    spk_zrf = 1.0 - mean_jsd
    summary = {
        "n_matched_samples": len(rows),
        "embedding_dim": next(iter(dims)),
        "mean_js_divergence": mean_jsd,
        "spk_zrf": spk_zrf,
        "formula": "spk-ZRF = 1 - mean(JSD); JSD is squared SciPy Jensen-Shannon distance",
        "preprocessing": "per-vector z-score normalization followed by softmax over embedding dimensions",
        "log_base": "SciPy default (natural logarithm), to match the cited public code",
        "unlearn_dir": str(args.unlearn_dir),
        "random_dir": str(args.random_dir),
    }

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    out_json = args.out_json or args.out_csv.with_suffix(".summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== spk-ZRF summary ===")
    print(f"Matched samples : {len(rows)}")
    print(f"Embedding dim   : {summary['embedding_dim']}")
    print(f"Mean JSD        : {mean_jsd:.6f}")
    print(f"spk-ZRF         : {spk_zrf:.6f}")
    print(f"Per-sample CSV  : {args.out_csv}")
    print(f"Summary JSON    : {out_json}")


if __name__ == "__main__":
    main()
