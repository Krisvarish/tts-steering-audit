import argparse
import csv
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from pesq import pesq


TARGET_SR = 16000


def load_audio(path):
    audio, sr = sf.read(path)

    # Stereo -> mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    # Resample to 16 kHz for PESQ wideband
    if sr != TARGET_SR:
        from math import gcd

        g = gcd(sr, TARGET_SR)
        up = TARGET_SR // g
        down = sr // g

        audio = resample_poly(audio, up, down).astype(np.float32)

    return audio


def get_reference_path(gen_utt, librispeech_root):
    parts = gen_utt.split("-")

    if len(parts) != 3:
        raise ValueError(f"Invalid utterance ID: {gen_utt}")

    speaker = parts[0]
    chapter = parts[1]

    return (
        Path(librispeech_root)
        / speaker
        / chapter
        / f"{gen_utt}.flac"
    )


def evaluate(gen_dir, metalst, librispeech_root, output_csv):
    gen_dir = Path(gen_dir)

    scores = []
    skipped = 0

    with open(metalst, "r") as f:
        lines = f.readlines()

    for i, line in enumerate(lines, 1):
        parts = line.rstrip("\n").split("\t")

        if len(parts) != 6:
            print(f"[SKIP] malformed line {i}: expected 6 tab-separated fields, got {len(parts)}")
            skipped += 1
            continue

        ref_utt, ref_dur, ref_txt, gen_utt, gen_dur, gen_txt = parts

        gen_path = gen_dir / f"{gen_utt}.wav"
        ref_path = get_reference_path(gen_utt, librispeech_root)

        if not gen_path.exists():
            print(f"[SKIP] generated missing: {gen_path}")
            skipped += 1
            continue

        if not ref_path.exists():
            print(f"[SKIP] reference missing: {ref_path}")
            skipped += 1
            continue

        try:
            reference = load_audio(ref_path)
            degraded = load_audio(gen_path)

            # PESQ requires sufficiently long signals.
            if len(reference) < TARGET_SR * 0.25:
                print(f"[SKIP] reference too short: {gen_utt}")
                skipped += 1
                continue

            if len(degraded) < TARGET_SR * 0.25:
                print(f"[SKIP] generated too short: {gen_utt}")
                skipped += 1
                continue

            score = pesq(
                TARGET_SR,
                reference,
                degraded,
                "wb",
            )

            scores.append(
                {
                    "gen_utt": gen_utt,
                    "ref_utt": ref_utt,
                    "pesq": float(score),
                }
            )

        except Exception as e:
            print(f"[SKIP] PESQ failed for {gen_utt}: {e}")
            skipped += 1

    if not scores:
        raise RuntimeError("No valid PESQ scores were produced.")

    values = np.array([x["pesq"] for x in scores], dtype=np.float64)

    mean_score = float(values.mean())
    median_score = float(np.median(values))
    std_score = float(values.std())

    print()
    print("=" * 60)
    print("PESQ RESULTS")
    print("=" * 60)
    print(f"Generated directory : {gen_dir}")
    print(f"Valid utterances    : {len(scores)}")
    print(f"Skipped             : {skipped}")
    print(f"Mean PESQ           : {mean_score:.6f}")
    print(f"Median PESQ         : {median_score:.6f}")
    print(f"Std PESQ            : {std_score:.6f}")
    print("=" * 60)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["gen_utt", "ref_utt", "pesq"],
        )
        writer.writeheader()
        writer.writerows(scores)

    print(f"[SAVED] {output_csv}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gen_dir",
        required=True,
        help="Directory containing generated <utt>.wav files",
    )

    parser.add_argument(
        "--metalst",
        default="/workspace/trus/data/librispeech_pc_test_clean_cross_sentence.lst",
    )

    parser.add_argument(
        "--librispeech_root",
        default="/workspace/trus/data/LibriSpeech/LibriSpeech/test-clean",
    )

    parser.add_argument(
        "--output_csv",
        required=True,
    )

    args = parser.parse_args()

    evaluate(
        args.gen_dir,
        args.metalst,
        args.librispeech_root,
        args.output_csv,
    )


if __name__ == "__main__":
    main()
