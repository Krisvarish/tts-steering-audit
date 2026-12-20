# Reproducibility and Provenance

## What is preserved

- All 7,010 generated WAV outputs (6,366 across the 27 unique evaluated conditions plus 644 excluded duplicate base LibriSpeech WAVs) are hosted at `https://huggingface.co/datasets/Krisvarish/audio-steering-wavs`.
- All 794 reference transcripts used for scoring are stored in `data/reference_transcripts.json`.
- Per-condition evaluation outputs from the unified T4 GPU run are summarized in `results/summary_metrics.csv`.
- Recovered raw WER rows for the 20-utterance X-Voice sweep are stored in `data/xvoice_alpha_sweep_wer_recovered.csv`.

## What was not preserved

The original standalone generation scripts inside the ephemeral Docker container were not saved in project archives:

- `build_libri_subspace.py`
- `eval_infer_libri_unseen_subspace.py`
- `infer_activation_xvoice_unseen.py`
- `eval_infer_xvoice_libri_baseline.py`
- `eval_infer_xvoice_libri_unseen.py`
- `eval_infer_xvoice_alpha_sweep.py`
- `eval_xvoice_wer.py`
- `eval_xvoice_speaker_sim.py`
- `eval_xvoice_alpha_sweep_wer.py`

The upstream X-Voice code was referenced at `https://github.com/sunnyxrxrx/X-Voice`, without a recorded commit hash. The modules in `src/reimpl/` are labeled reference re-implementations, not copies of the lost container scripts.

## Corrections made during audit

1. **X-Voice 20-utterance sweep speaker count.** All 20 utterances in `xvoice_alpha_sweep` belong to a single speaker (`1995`, chapters `1826` and `1836`), not 10 speakers.
2. **Dynamic-alpha equation.** Earlier project drafts wrote an additive rule. The recovered container patch (`src/reimpl/dynamic_alpha.py`) uses a multiplicative z-score rule: `alpha_base * (1 + beta * max((tau - cbar) / sigma, 0))`, clipped to `[0.5, 2.0]`, with `alpha_base=0.8` and `beta=0.3`.
3. **Enrollment protocol.** `evaluate_all.py` computes cosine SIM, `id@1`, `id@5`, and EER using strict leave-one-out speaker centroids built from each track's matched unsteered baseline utterances (excluding the query utterance ID itself), rather than original human FLAC files.
4. **spk-ZRF.** Earlier drafts copied F5-TTS literature values (`0.906`, `0.913`) into X-Voice tables. Promptless control audio was never generated for X-Voice or the SVD sweep, so those entries were removed.
5. **Pretraining membership.** Whether LibriSpeech `test-clean` speakers appeared during pretraining of F5-TTS (`Emilia_ZH_EN`) or X-Voice is unverified.

## Runtime notes

- On Python 3.13 environments (such as Google Colab), `faster-whisper` can fail inside `av.open()` due to a newer PyAV dropping `metadata_errors`. `evaluate_all.py` avoids PyAV by decoding with `soundfile` and passing float32 numpy audio directly.
- When PyTorch ships CUDA 13 libraries, `ctranslate2` still requires `libcublas.so.12`. Install `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` and prepend their `lib` folders to `LD_LIBRARY_PATH`, as shown in `notebooks/run_evaluation_colab.ipynb`.
