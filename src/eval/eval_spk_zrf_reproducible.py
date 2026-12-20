#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible Speaker Zero-Retrain Forgetting (spk-ZRF) Evaluator.
Implements both the official Kim et al. (ICML 2025) raw softmax formulation
and the TruS row-wise standardized adaptation.

Authors: Krisvarish Venkatesan, E M Krishnan, Riya Kumari, Dr. K. Mohanaprasad
Institution: School of Electronics Engineering (SENSE), Vellore Institute of Technology (VIT), Chennai
"""

import argparse
import json
import math
import os
import sys
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torchaudio
from transformers import AutoFeatureExtractor, WavLMForXVector

def get_args():
    parser = argparse.ArgumentParser(description="Audited Reproducible spk-ZRF Evaluator")
    parser.add_argument("--theta_dir", type=str, required=True,
                        help="Directory containing unprompted/unconditioned baseline audio (theta)")
    parser.add_argument("--tminus_dir", type=str, required=True,
                        help="Directory containing prompt-conditioned steered audio (theta^-)")
    parser.add_argument("--out_jsonl", type=str, default="_spkzrf_results_audited.jsonl",
                        help="Path to save per-sample and aggregate results")
    parser.add_argument("--sv_model", type=str, default="microsoft/wavlm-base-plus-sv",
                        help="HuggingFace model ID for speaker verification encoder")
    parser.add_argument("--target_sr", type=int, default=16000,
                        help="Target sampling rate (Hz)")
    parser.add_argument("--mode", type=str, default="standardized", choices=["standardized", "raw_softmax"],
                        help="Standardized (TruS adaptation with row-wise z-scoring) or raw_softmax (Kim et al. 2025 Eq. 10)")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for embedding extraction")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Inference device (cuda or cpu)")
    return parser.parse_args()

def load_and_resample(wav_path: str, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(wav_path)
    if wav.dtype != torch.float32:
        wav = wav.to(torch.float32)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0)

def zscore_rowwise(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Row-wise z-score standardization across the feature dimension D."""
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    return (x - mean) / (std + eps)

def jensen_shannon_divergence(P: torch.Tensor, Q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Computes Jensen-Shannon divergence bounded in [0, 1] via base-2 normalization (1 / ln 2).
    """
    P = P.clamp(min=eps)
    Q = Q.clamp(min=eps)
    M = 0.5 * (P + Q)
    kl_pm = torch.sum(P * (torch.log(P) - torch.log(M)), dim=-1)
    kl_qm = torch.sum(Q * (torch.log(Q) - torch.log(M)), dim=-1)
    jsd = 0.5 * (kl_pm + kl_qm)
    jsd_norm = jsd / math.log(2.0)
    return jsd_norm.clamp(min=0.0, max=1.0)

def evaluate_pairs(pairs: List[Tuple[str, str, str]],
                   model_name: str,
                   target_sr: int,
                   mode: str,
                   device_str: str,
                   batch_size: int = 4) -> Tuple[List[Dict], float]:
    device = torch.device(device_str)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = WavLMForXVector.from_pretrained(model_name).to(device)
    model.eval()

    results = []
    jsd_scores = []

    for i in range(0, len(pairs), batch_size):
        batch_pairs = pairs[i:i + batch_size]
        wavs_th = [load_and_resample(p[1], target_sr).numpy() for p in batch_pairs]
        wavs_tm = [load_and_resample(p[2], target_sr).numpy() for p in batch_pairs]

        inp_th = feature_extractor(wavs_th, sampling_rate=target_sr, return_tensors="pt", padding=True).to(device)
        inp_tm = feature_extractor(wavs_tm, sampling_rate=target_sr, return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            emb_th = model(**inp_th).embeddings # (B, D)
            emb_tm = model(**inp_tm).embeddings # (B, D)

        if mode == "standardized":
            z_th = zscore_rowwise(emb_th)
            z_tm = zscore_rowwise(emb_tm)
            P = torch.softmax(z_th, dim=-1)
            Q = torch.softmax(z_tm, dim=-1)
        elif mode == "raw_softmax":
            P = torch.softmax(emb_th, dim=-1)
            Q = torch.softmax(emb_tm, dim=-1)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        jsd = jensen_shannon_divergence(P, Q).cpu().numpy()

        for k, (uid, _, _) in enumerate(batch_pairs):
            score = float(jsd[k])
            spkzrf_k = 1.0 - score
            jsd_scores.append(score)
            results.append({
                "id": uid,
                "jsd": score,
                "spkzrf": spkzrf_k,
                "mode": mode
            })

    mean_spkzrf = float(1.0 - np.mean(jsd_scores)) if jsd_scores else 0.0
    return results, mean_spkzrf

def main():
    args = get_args()
    print(f"[INFO] Initializing Audited spk-ZRF Evaluator in mode='{args.mode}'...")
    
    # Match paired files by stem ID
    theta_files = {os.path.splitext(f)[0]: os.path.join(args.theta_dir, f) 
                   for f in os.listdir(args.theta_dir) if f.endswith(('.wav', '.flac'))}
    tminus_files = {os.path.splitext(f)[0]: os.path.join(args.tminus_dir, f) 
                    for f in os.listdir(args.tminus_dir) if f.endswith(('.wav', '.flac'))}

    common_ids = sorted(list(set(theta_files.keys()) & set(tminus_files.keys())))
    print(f"[INFO] Discovered {len(common_ids)} matched pairs between theta and theta^- directories.")

    if not common_ids:
        print("[ERROR] No common utterance IDs found between provided directories!")
        sys.exit(1)

    pairs = [(uid, theta_files[uid], tminus_files[uid]) for uid in common_ids]
    results, aggregate_spkzrf = evaluate_pairs(
        pairs=pairs,
        model_name=args.sv_model,
        target_sr=args.target_sr,
        mode=args.mode,
        device_str=args.device,
        batch_size=args.batch_size
    )

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
        f.write(f"\nSPKZRF: {aggregate_spkzrf:.5f}\n")

    print(f"[SUCCESS] Evaluated {len(results)} samples.")
    print(f"Aggregate spk-ZRF ({args.mode}): {aggregate_spkzrf:.5f}")
    print(f"Results saved to: {args.out_jsonl}")

if __name__ == "__main__":
    main()
