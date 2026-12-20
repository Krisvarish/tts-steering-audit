#!/usr/bin/env python3
"""Reproduce paired bootstrap tests, outlier trimming, and matched-20 tables."""

import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


PAIRS = [
    ("libri_alpha_1p2", "libri_split_alpha", "wer", "wer_pct", "WER split vs alpha=1.2 (LibriSpeech)"),
    ("libri_alpha_1p2", "libri_dynamic", "wer", "wer_pct", "WER dynamic vs alpha=1.2 (LibriSpeech)"),
    ("libri_alpha_0p8", "libri_dynamic", "wer", "wer_pct", "WER dynamic vs alpha=0.8 (LibriSpeech)"),
    ("libri_svd_k4", "libri_svd_k8", "utmos", "utmos", "UTMOS K=8 vs K=4 (LibriSpeech)"),
    ("libri_baseline", "libri_svd_k8", "utmos", "utmos", "UTMOS K=8 vs baseline (LibriSpeech)"),
    ("libri_baseline", "libri_svd_k1", "utmos", "utmos", "UTMOS K=1 vs baseline (LibriSpeech)"),
    ("libri_baseline", "libri_alpha_1p2", "utmos", "utmos", "UTMOS alpha=1.2 vs baseline (LibriSpeech)"),
    ("libritts_baseline", "libritts_trus", "wer", "wer_pct", "WER TruS vs baseline (LibriTTS)"),
    ("libritts_trus", "libritts_dynamic", "wer", "wer_pct", "WER dynamic vs TruS (LibriTTS)"),
    ("libritts_trus", "libritts_dynamic", "utmos", "utmos", "UTMOS dynamic vs TruS (LibriTTS)"),
    ("vctk_baseline", "vctk_trus", "wer", "wer_pct", "WER TruS vs baseline (VCTK)"),
    ("vctk_trus", "vctk_dynamic", "wer", "wer_pct", "WER dynamic vs TruS (VCTK)"),
    ("vctk_trus", "vctk_dynamic", "utmos", "utmos", "UTMOS dynamic vs TruS (VCTK)"),
    ("xvoice_baseline", "xvoice_flat_a1p2", "wer", "wer_pct", "WER alpha=1.2 vs baseline (X-Voice)"),
    ("xvoice_baseline", "xvoice_dynamic", "wer", "wer_pct", "WER dynamic vs baseline (X-Voice)"),
    ("xvoice_flat_a1p2", "xvoice_dynamic", "wer", "wer_pct", "WER dynamic vs alpha=1.2 (X-Voice)"),
    ("xvoice_baseline", "xvoice_flat_a1p2", "utmos", "utmos", "UTMOS alpha=1.2 vs baseline (X-Voice)"),
    ("xvoice_flat_a1p2", "xvoice_dynamic", "utmos", "utmos", "UTMOS dynamic vs alpha=1.2 (X-Voice)"),
]


def paired_bootstrap(
    a_dict: dict,
    b_dict: dict,
    kind: str,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[int, float, float, float, float, float, float]:
    ids = sorted(set(a_dict) & set(b_dict))
    if kind == "wer":
        va = np.array([a_dict[i]["wer"] for i in ids], dtype=np.float64) * 100.0
        vb = np.array([b_dict[i]["wer"] for i in ids], dtype=np.float64) * 100.0
    else:
        va = np.array([a_dict[i] for i in ids], dtype=np.float64)
        vb = np.array([b_dict[i] for i in ids], dtype=np.float64)
    diff = vb - va
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    p = 2.0 * min(float(np.mean(means >= 0.0)), float(np.mean(means <= 0.0)))
    return (
        len(ids),
        float(va.mean()),
        float(vb.mean()),
        float(diff.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
        p,
    )


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=str, required=True, help="Path to eval_out_bundle.zip")
    ap.add_argument("--out-dir", type=str, default="results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(args.bundle)

    paired_rows = []
    for cond_a, cond_b, kind, unit, label in PAIRS:
        da = json.loads(z.read(f"eval_out/cache/{cond_a}_{kind}.json"))
        db = json.loads(z.read(f"eval_out/cache/{cond_b}_{kind}.json"))
        n, ma, mb, md, lo, hi, p = paired_bootstrap(da, db, kind)
        paired_rows.append({
            "comparison": label,
            "cond_a": cond_a,
            "cond_b": cond_b,
            "metric": unit,
            "n": n,
            "mean_a": round(ma, 4),
            "mean_b": round(mb, 4),
            "diff_b_minus_a": round(md, 4),
            "ci95_lo": round(lo, 4),
            "ci95_hi": round(hi, 4),
            "p_two_sided": round(p, 6),
        })
    write_csv(out_dir / "paired_stats.csv", paired_rows)

    outlier_conds = [
        "libri_alpha_1p6",
        "libri_alpha_2p0",
        "libri_svd_k4",
        "libri_svd_k8",
        "libritts_trus",
        "libritts_dynamic",
        "vctk_trus",
        "vctk_dynamic",
        "xvoice_flat_a1p2",
        "xvoice_dynamic",
    ]
    outlier_rows = []
    for cond in outlier_conds:
        d = json.loads(z.read(f"eval_out/cache/{cond}_wer.json"))
        raw_err = sum(v["S"] + v["D"] + v["I"] for v in d.values())
        raw_nw = sum(v["Nw"] for v in d.values())
        trim_err = sum(v["S"] + v["D"] + v["I"] for v in d.values() if v["wer"] <= 1.0)
        trim_nw = sum(v["Nw"] for v in d.values() if v["wer"] <= 1.0)
        worst_id, worst = max(d.items(), key=lambda kv: kv[1]["S"] + kv[1]["D"] + kv[1]["I"])
        outlier_rows.append({
            "condition": cond,
            "n_total": len(d),
            "n_wer_gt_100pct": sum(v["wer"] > 1.0 for v in d.values()),
            "raw_wer_pct": round(100.0 * raw_err / max(1, raw_nw), 4),
            "trimmed_wer_pct": round(100.0 * trim_err / max(1, trim_nw), 4),
            "worst_utt": worst_id,
            "worst_S": worst["S"],
            "worst_D": worst["D"],
            "worst_I": worst["I"],
        })
    write_csv(out_dir / "outlier_audit.csv", outlier_rows)

    ids20 = sorted(json.loads(z.read("eval_out/cache/xv_sweep_a0p2_utmos.json")).keys())
    m20_conds = [
        "xvoice_baseline",
        "xv_sweep_a0p1",
        "xv_sweep_a0p2",
        "xv_sweep_a0p4",
        "xv_sweep_a0p6",
        "xv_sweep_a0p8",
        "xv_sweep_a1p0",
        "xvoice_flat_a1p2",
        "xvoice_dynamic",
    ]
    raw_base_e = z.read("eval_out/cache/xvoice_baseline_ecapa_embs.npz")
    bz = np.load(io.BytesIO(raw_base_e))
    spk_e: Dict[str, List[Tuple[str, np.ndarray]]] = defaultdict(list)
    for u in bz.files:
        spk_e[u.split("-")[0]].append((u, bz[u]))

    m20_rows = []
    for cond in m20_conds:
        u_map = json.loads(z.read(f"eval_out/cache/{cond}_utmos.json"))
        w_map = json.loads(z.read(f"eval_out/cache/{cond}_wer.json"))
        ez = np.load(io.BytesIO(z.read(f"eval_out/cache/{cond}_ecapa_embs.npz")))
        utmos_vals = [u_map[i] for i in ids20 if i in u_map]
        tot_s = sum(w_map[i]["S"] for i in ids20 if i in w_map)
        tot_d = sum(w_map[i]["D"] for i in ids20 if i in w_map)
        tot_i = sum(w_map[i]["I"] for i in ids20 if i in w_map)
        tot_n = sum(w_map[i]["Nw"] for i in ids20 if i in w_map)
        sims, top1 = [], []
        for u in ids20:
            ts = u.split("-")[0]
            en = ez[u] / (np.linalg.norm(ez[u]) + 1e-12)
            scored = []
            for spk, vecs in spk_e.items():
                c = np.mean([v for uu, v in vecs if uu != u], axis=0)
                c /= np.linalg.norm(c) + 1e-12
                sc = float(np.dot(en, c))
                scored.append((sc, spk))
                if spk == ts:
                    sims.append(sc)
            scored.sort(reverse=True)
            top1.append(1.0 if scored[0][1] == ts else 0.0)
        m20_rows.append({
            "condition": cond,
            "n": len(ids20),
            "wer_corpus_pct": round(100.0 * (tot_s + tot_d + tot_i) / max(1, tot_n), 4),
            "S": tot_s,
            "D": tot_d,
            "I": tot_i,
            "Nw": tot_n,
            "utmos_mean": round(float(np.mean(utmos_vals)), 4),
            "ecapa_sim_mean": round(float(np.mean(sims)), 4),
            "ecapa_id_at_1": round(float(np.mean(top1)), 4),
        })
    write_csv(out_dir / "matched20_xvoice.csv", m20_rows)
    print(f"wrote paired_stats.csv ({len(paired_rows)}), outlier_audit.csv ({len(outlier_rows)}), matched20_xvoice.csv ({len(m20_rows)})")


if __name__ == "__main__":
    main()
