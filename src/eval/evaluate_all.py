#!/usr/bin/env python3
"""Evaluate generated TTS steering outputs across WER, speaker SIM/re-ID, and UTMOS.

Supports either a local directory of generated WAVs (--audio-root) or automatic
download from a Hugging Face dataset repository (--hf-repo). Results are cached
per condition under <out-dir>/cache so interrupted runs resume cleanly.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


CONDITIONS = [
    ("libri_baseline", "LibriSpeech", "flat", "Libri_out/results_steered/baseline_unsteered_r10_lt_mu_plus_sigma", None),
    ("libri_alpha_0p5", "LibriSpeech", "flat", "Libri_out/results_steered/alpha_0p5_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_alpha_0p8", "LibriSpeech", "flat", "Libri_out/results_steered/alpha_0p8_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_alpha_1p2", "LibriSpeech", "flat", "Libri_out/results_steered/alpha_1p2_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_alpha_1p6", "LibriSpeech", "flat", "Libri_out/results_steered/alpha_1p6_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_alpha_2p0", "LibriSpeech", "flat", "Libri_out/results_steered/alpha_2p0_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_split_alpha", "LibriSpeech", "flat", "Libri_out/results_steered/split_alpha_test_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_dynamic", "LibriSpeech", "flat", "Libri_out/results_steered/dynamic_alpha_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_svd_k1", "LibriSpeech", "flat", "Libri_out/results_steered/subspace_k1_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_svd_k2", "LibriSpeech", "flat", "Libri_out/results_steered/subspace_k2_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_svd_k4", "LibriSpeech", "flat", "Libri_out/results_steered/subspace_k4_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libri_svd_k8", "LibriSpeech", "flat", "Libri_out/results_steered/subspace_k8_r10_lt_mu_plus_sigma", "libri_baseline"),
    ("libritts_baseline", "LibriTTS", "flat", "LibriTTS_out/results_steered/libritts_baseline_unsteered_r10_lt_mu_plus_sigma", None),
    ("libritts_trus", "LibriTTS", "flat", "LibriTTS_out/results_steered/libritts_run_r10_lt_mu_plus_sigma", "libritts_baseline"),
    ("libritts_dynamic", "LibriTTS", "flat", "LibriTTS_out/results_steered/libritts_dynamic_alpha_r10_lt_mu_plus_sigma", "libritts_baseline"),
    ("vctk_baseline", "VCTK", "flat", "VCTK_out/results_steered/vctk_baseline_unsteered_r10_lt_mu_plus_sigma", None),
    ("vctk_trus", "VCTK", "flat", "VCTK_out/results_steered/vctk_run_r10_lt_mu_plus_sigma", "vctk_baseline"),
    ("vctk_dynamic", "VCTK", "flat", "VCTK_out/results_steered/vctk_dynamic_alpha_r10_lt_mu_plus_sigma", "vctk_baseline"),
    ("xvoice_baseline", "XVoice", "nested", "Libri_out/results_steered/xvoice_baseline", None),
    ("xvoice_flat_a1p2", "XVoice", "nested", "Libri_out/results_steered/xvoice_flat_alpha1p2", "xvoice_baseline"),
    ("xvoice_dynamic", "XVoice", "nested", "Libri_out/results_steered/xvoice_dynamic_alpha_0p4_0p8", "xvoice_baseline"),
    ("xv_sweep_a0p1", "XVoice20", "nested", "Libri_out/results_steered/xvoice_alpha_sweep/alpha0p1", "xvoice_baseline"),
    ("xv_sweep_a0p2", "XVoice20", "nested", "Libri_out/results_steered/xvoice_alpha_sweep/alpha0p2", "xvoice_baseline"),
    ("xv_sweep_a0p4", "XVoice20", "nested", "Libri_out/results_steered/xvoice_alpha_sweep/alpha0p4", "xvoice_baseline"),
    ("xv_sweep_a0p6", "XVoice20", "nested", "Libri_out/results_steered/xvoice_alpha_sweep/alpha0p6", "xvoice_baseline"),
    ("xv_sweep_a0p8", "XVoice20", "nested", "Libri_out/results_steered/xvoice_alpha_sweep/alpha0p8", "xvoice_baseline"),
    ("xv_sweep_a1p0", "XVoice20", "nested", "Libri_out/results_steered/xvoice_alpha_sweep/alpha1p0", "xvoice_baseline"),
]


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def speaker_id_from_utt(utt_id: str) -> str:
    return utt_id.split("-")[0]


def discover_wavs(audio_root: Path, rel_path: str, layout: str) -> Dict[str, Path]:
    d = audio_root / rel_path
    if not d.exists():
        alt = audio_root / "generated_wavs" / rel_path
        if not alt.exists():
            return {}
        d = alt
    out: Dict[str, Path] = {}
    if layout == "flat":
        for f in sorted(d.glob("*.wav")):
            out[f.stem] = f
    else:
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            wavs = sorted(sub.glob("*.wav"))
            if wavs:
                out[sub.name] = wavs[0]
    return out


def bootstrap_ci(values: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def levenshtein_sdi(ref_words: List[str], hyp_words: List[str]) -> Tuple[int, int, int]:
    n, m = len(ref_words), len(hyp_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            best = dp[i - 1][j - 1] + cost
            op = "OK" if cost == 0 else "S"
            if dp[i - 1][j] + 1 < best:
                best = dp[i - 1][j] + 1
                op = "D"
            if dp[i][j - 1] + 1 < best:
                best = dp[i][j - 1] + 1
                op = "I"
            dp[i][j] = best
            bt[i][j] = op
    s = d = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == "OK":
            i -= 1
            j -= 1
        elif op == "S":
            s += 1
            i -= 1
            j -= 1
        elif op == "D":
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, d, ins


def load_mono_16k(path: Path):
    import torch
    import torchaudio

    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())
    except Exception:
        wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    return wav


def compute_gallery_metrics(
    embs_test: Dict[str, np.ndarray],
    embs_enroll: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Leave-one-out closed-set speaker re-ID (id@1, id@5), EER, and cosine SIM."""
    spk_to_embs: Dict[str, List[Tuple[str, np.ndarray]]] = defaultdict(list)
    for uid, emb in embs_enroll.items():
        spk_to_embs[speaker_id_from_utt(uid)].append((uid, emb))
    spks = sorted(spk_to_embs.keys())
    if len(spks) < 2:
        return {}

    same_sims, diff_sims, top1, top5 = [], [], [], []
    for uid, emb in embs_test.items():
        true_spk = speaker_id_from_utt(uid)
        if true_spk not in spk_to_embs:
            continue
        en = emb / (np.linalg.norm(emb) + 1e-12)
        scores = []
        for spk in spks:
            # Exclude query utterance ID so subset comparisons remain leak-free.
            vecs = [v for u, v in spk_to_embs[spk] if u != uid]
            if not vecs:
                continue
            centroid = np.mean(vecs, axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
            sc = float(np.dot(en, centroid))
            scores.append((sc, spk))
            if spk == true_spk:
                same_sims.append(sc)
            else:
                diff_sims.append(sc)
        scores.sort(key=lambda x: x[0], reverse=True)
        ranked = [s for _, s in scores]
        top1.append(1.0 if ranked[0] == true_spk else 0.0)
        top5.append(1.0 if true_spk in ranked[: min(5, len(ranked))] else 0.0)

    eer = float("nan")
    if same_sims and diff_sims:
        s_arr = np.asarray(same_sims)
        d_arr = np.asarray(diff_sims)
        ts = np.linspace(min(s_arr.min(), d_arr.min()), max(s_arr.max(), d_arr.max()), 500)
        far = np.array([np.mean(d_arr >= t) for t in ts])
        frr = np.array([np.mean(s_arr < t) for t in ts])
        idx = int(np.argmin(np.abs(far - frr)))
        eer = float(0.5 * (far[idx] + frr[idx]))

    ci_lo, ci_hi = bootstrap_ci(same_sims)
    return {
        "sim_mean": float(np.mean(same_sims)) if same_sims else float("nan"),
        "sim_ci_lo": ci_lo,
        "sim_ci_hi": ci_hi,
        "id_at_1": float(np.mean(top1)) if top1 else float("nan"),
        "id_at_5": float(np.mean(top5)) if top5 else float("nan"),
        "eer": eer,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", type=str, default=None)
    ap.add_argument("--hf-repo", type=str, default=None)
    ap.add_argument("--transcripts", type=str, default="data/reference_transcripts.json")
    ap.add_argument("--out-dir", type=str, default="eval_out")
    ap.add_argument("--whisper-model", type=str, default="large-v3")
    ap.add_argument("--with-utmos", action="store_true")
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--skip-sv", action="store_true")
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.audio_root:
        audio_root = Path(args.audio_root)
    elif args.hf_repo:
        from huggingface_hub import snapshot_download

        audio_root = Path(snapshot_download(repo_id=args.hf_repo, repo_type="dataset"))
    else:
        raise SystemExit("Provide either --audio-root or --hf-repo")

    with open(args.transcripts, "r", encoding="utf-8") as f:
        transcripts: Dict[str, str] = json.load(f)

    selected = CONDITIONS
    if args.only:
        want = {x.strip() for x in args.only.split(",")}
        selected = [c for c in CONDITIONS if c[0] in want or c[4] in want]

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    asr_model = None
    wavlm_fe = wavlm_model = None
    ecapa_model = None
    utmos_model = None

    if not args.skip_asr:
        from faster_whisper import WhisperModel

        compute_type = "float16" if device == "cuda" else "int8"
        asr_model = WhisperModel(args.whisper_model, device=device, compute_type=compute_type)

    if not args.skip_sv:
        from transformers import AutoFeatureExtractor, WavLMForXVector

        wavlm_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        wavlm_model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
        try:
            from speechbrain.inference.speaker import EncoderClassifier

            sb_device = "cuda:0" if device == "cuda" else "cpu"
            ecapa_model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": sb_device},
            )
        except Exception as exc:
            print(f"warn: could not load ECAPA-TDNN: {exc}")

    if args.with_utmos:
        try:
            utmos_model = torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
            ).to(device).eval()
        except Exception as exc:
            print(f"warn: could not load UTMOS: {exc}")

    wavlm_store: Dict[str, Dict[str, np.ndarray]] = {}
    ecapa_store: Dict[str, Dict[str, np.ndarray]] = {}
    wer_store: Dict[str, Dict[str, dict]] = {}
    summary_rows: List[dict] = []

    for name, corpus, layout, rel_path, enroll_name in selected:
        wavs = discover_wavs(audio_root, rel_path, layout)
        if not wavs:
            print(f"skip: {name} (missing {rel_path})")
            continue
        print(f"running: {name} ({corpus}, N={len(wavs)})")
        row = {"condition": name, "corpus": corpus, "n_wavs": len(wavs)}

        if not args.skip_asr:
            wer_cache = cache_dir / f"{name}_wer.json"
            if wer_cache.exists():
                per_sample = json.loads(wer_cache.read_text(encoding="utf-8"))
            else:
                per_sample = {}
                for uid, wp in wavs.items():
                    if uid not in transcripts:
                        continue
                    # Pass numpy audio directly to avoid PyAV API mismatches across versions.
                    wav_16k = load_mono_16k(wp).squeeze(0).numpy().astype(np.float32)
                    segs, _ = asr_model.transcribe(wav_16k, beam_size=5, language="en", temperature=0.0)
                    hyp = " ".join(s.text for s in segs)
                    ref_w = normalize_text(transcripts[uid]).split()
                    hyp_w = normalize_text(hyp).split()
                    s, d, ins = levenshtein_sdi(ref_w, hyp_w)
                    per_sample[uid] = {
                        "ref": transcripts[uid],
                        "hyp": hyp.strip(),
                        "S": s,
                        "D": d,
                        "I": ins,
                        "Nw": len(ref_w),
                        "wer": (s + d + ins) / max(1, len(ref_w)),
                    }
                wer_cache.write_text(json.dumps(per_sample, indent=1), encoding="utf-8")
            wer_store[name] = per_sample
            tot_s = sum(v["S"] for v in per_sample.values())
            tot_d = sum(v["D"] for v in per_sample.values())
            tot_i = sum(v["I"] for v in per_sample.values())
            tot_n = sum(v["Nw"] for v in per_sample.values())
            wers = [v["wer"] for v in per_sample.values()]
            lo, hi = bootstrap_ci(wers)
            row.update({
                "wer_corpus_pct": round(100.0 * (tot_s + tot_d + tot_i) / max(1, tot_n), 4),
                "S": tot_s,
                "D": tot_d,
                "I": tot_i,
                "Nw": tot_n,
                "wer_mean_pct": round(100.0 * float(np.mean(wers)), 4) if wers else None,
                "wer_ci_lo_pct": round(100.0 * lo, 4),
                "wer_ci_hi_pct": round(100.0 * hi, 4),
            })

        if not args.skip_sv:
            w_cache = cache_dir / f"{name}_wavlm_embs.npz"
            if w_cache.exists():
                z = np.load(w_cache)
                wavlm_embs = {k: z[k] for k in z.files}
            else:
                wavlm_embs = {}
                with torch.no_grad():
                    for uid, wp in wavs.items():
                        wav = load_mono_16k(wp).squeeze(0).numpy()
                        inp = wavlm_fe(wav, sampling_rate=16000, return_tensors="pt", padding=True)
                        inp = {k: v.to(device) for k, v in inp.items()}
                        wavlm_embs[uid] = wavlm_model(**inp).embeddings[0].cpu().numpy()
                np.savez(w_cache, **wavlm_embs)
            wavlm_store[name] = wavlm_embs
            ref_key = enroll_name if enroll_name in wavlm_store else name
            for k, v in compute_gallery_metrics(wavlm_embs, wavlm_store[ref_key]).items():
                row[f"wavlm_{k}"] = round(v, 5)

            if ecapa_model is not None:
                e_cache = cache_dir / f"{name}_ecapa_embs.npz"
                if e_cache.exists():
                    z = np.load(e_cache)
                    ecapa_embs = {k: z[k] for k in z.files}
                else:
                    ecapa_embs = {}
                    with torch.no_grad():
                        for uid, wp in wavs.items():
                            wav = load_mono_16k(wp).to(device)
                            ecapa_embs[uid] = ecapa_model.encode_batch(wav).squeeze().cpu().numpy()
                    np.savez(e_cache, **ecapa_embs)
                ecapa_store[name] = ecapa_embs
                ref_key = enroll_name if enroll_name in ecapa_store else name
                for k, v in compute_gallery_metrics(ecapa_embs, ecapa_store[ref_key]).items():
                    row[f"ecapa_{k}"] = round(v, 5)

        if utmos_model is not None:
            u_cache = cache_dir / f"{name}_utmos.json"
            if u_cache.exists():
                scores = json.loads(u_cache.read_text(encoding="utf-8"))
            else:
                scores = {}
                with torch.no_grad():
                    for uid, wp in wavs.items():
                        wav = load_mono_16k(wp).to(device)
                        scores[uid] = float(utmos_model(wav, 16000).item())
                u_cache.write_text(json.dumps(scores, indent=1), encoding="utf-8")
            vals = list(scores.values())
            lo, hi = bootstrap_ci(vals)
            row["utmos_mean"] = round(float(np.mean(vals)), 4) if vals else None
            row["utmos_ci_lo"] = round(lo, 4)
            row["utmos_ci_hi"] = round(hi, 4)

        summary_rows.append(row)

    if summary_rows:
        keys = sorted({k for r in summary_rows for k in r.keys()})
        csv_path = out_dir / "summary_metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(summary_rows)
        (out_dir / "summary_metrics.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
        print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
