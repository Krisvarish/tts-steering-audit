# tts-steering-audit

Unified re-evaluation of training-free activation steering for speaker-identity suppression in zero-shot text-to-speech across F5-TTS V1 Base and X-Voice Stage-1.

The repository evaluates 27 generated experimental conditions (6,366 condition-utterance audio files hosted on Hugging Face) under one consistent pipeline: Faster-Whisper `large-v3` WER, UTMOS neural naturalness (`utmos22_strong`), dual-encoder speaker verification (SpeechBrain ECAPA-TDNN and Microsoft WavLM-base-plus-sv), strict leave-one-out closed-set re-identification (`id@1`, `id@5`, EER), and 10,000-resample paired bootstrap tests.

## Main results

- Wideband PESQ compressed baseline and degraded SVD outputs into 1.057 to 1.092, hiding a large perceptual drop. UTMOS falls from 3.86 (baseline) to 2.87 (`K=4`) and 1.70 (`K=8`, diff = -1.17, p < 0.0001).
- Cutting ECAPA cosine similarity by 11.7% to 44.6% across the 17 full steered conditions does not defeat closed-set 10-speaker re-identification. ECAPA `id@1` stays between 90.0% and 100.0% (including 91.9% at `K=8`). WavLM-base-plus-sv `id@1` ranges from 64.9% to 93.2%.
- Matching previously unscored unsteered baselines shows that steering causes significant WER increases on LibriTTS (+5.20 pp, p < 0.0001), VCTK (+5.06 pp, p < 0.0001), and X-Voice (+2.68 pp, p < 0.0001).
- Multiplicative z-score dynamic-alpha scheduling reduces WER relative to uniform steering on LibriTTS (-2.53 pp, p = 0.0084) and X-Voice (-1.39 pp, p = 0.0052; UTMOS +0.65, p < 0.0001), with no significant gain on LibriSpeech (p = 0.163) or VCTK (p = 0.507).
- Single-utterance repetition loops inflate raw WER in high-strength conditions (for example, `5142-36377-0013` with 112 insertions shifts SVD `K=4` from 2.95% to 4.85%).

## Structure

- `data/`
  - `conditions_manifest.csv`: all 27 conditions and their paths inside the Hugging Face dataset.
  - `reference_transcripts.json`: 794 reference transcripts covering all evaluated utterances.
  - `xvoice_alpha_sweep_wer_recovered.csv`: 120-row raw log recovered from container terminal output (all 20 utterances belong to speaker `1995`).
- `src/eval/`
  - `evaluate_all.py`: main resumable evaluation script (WER, ECAPA, WavLM, UTMOS).
  - `analyze_results.py`: computes `paired_stats.csv`, `outlier_audit.csv`, and `matched20_xvoice.csv` from `eval_out_bundle.zip`.
  - `eval_pesq.py`: recovered wideband PESQ evaluation script.
  - `compute_spk_zrf.py`: recovered spk-ZRF helper operating on saved speaker embeddings.
  - `eval_spk_zrf_reproducible.py`: standalone spk-ZRF helper.
- `src/reimpl/`
  - `dynamic_alpha.py`: exact multiplicative z-score `compute_dynamic_alphas` function recovered from project logs.
  - `subspace_svd.py`: reference re-implementation of centered cohort SVD basis extraction and rank-K projection.
- `notebooks/run_evaluation_colab.ipynb`: Colab notebook configured for a free T4 GPU, including the cuBLAS 12 library path fix for `faster-whisper`.
- `results/`
  - `summary_metrics.csv`: metrics across all 27 conditions plus matched-20 X-Voice slices.
  - `paired_stats.csv`: 18 paired 10,000-resample bootstrap comparisons.
  - `outlier_audit.csv`: raw vs trimmed WER for repetition-loop outliers.
  - `matched20_xvoice.csv`: matched 20-utterance single-speaker (`1995`) slice across alpha in [0.0, 1.2] and dual-band (`0.4/0.8`).

## Audio dataset and demo

Generated WAV files (7,010 files total; 6,366 across the 27 unique evaluated conditions plus 644 excluded duplicate base LibriSpeech WAVs) are hosted on Hugging Face:

`https://huggingface.co/datasets/Krisvarish/audio-steering-wavs`

Interactive audio-sample demo page:

`https://krisvarish-audio-steering-demo.static.hf.space/`

## Running the evaluation

Install dependencies:

```bash
pip install -r requirements.txt
```

On Colab or Linux with CUDA 12 libraries available:

```bash
python3 src/eval/evaluate_all.py \
  --hf-repo Krisvarish/audio-steering-wavs \
  --transcripts data/reference_transcripts.json \
  --out-dir eval_out \
  --with-utmos
```

To regenerate the statistical summary tables from an evaluation bundle zip:

```bash
python3 src/eval/analyze_results.py \
  --bundle eval_out_bundle.zip \
  --out-dir results
```

## Notes on provenance

See `REPRODUCIBILITY.md` for details on missing container generation scripts, enrollment protocol differences from earlier drafts, and the corrected dynamic-alpha formula.

## License

MIT License. See `LICENSE`.
