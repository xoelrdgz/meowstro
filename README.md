# Meowstro

A causal Music Transformer built from scratch in PyTorch and trained on **MAESTRO v3.0.0** (1,276 classical piano performances, 21.38M training tokens) to generate polyphonic piano music.

## Architecture & Pipeline

- **[tokenizer.py](tokenizer.py)**: 274-token Music Transformer event vocabulary (`<PAD>`, `<BOS>`, 88 `NOTE_ON`, 88 `NOTE_OFF`, 80 `TIME_SHIFT` in 20 ms steps up to 1.6 s, 16 `VELOCITY` bins) with sustain pedal (`CC64`) baked into note durations.
- **[model.py](model.py)**: Causal decoder-only Transformer in pure PyTorch with Pre-RMSNorm (FP32 variance reduction), RoPE, SwiGLU, tied embeddings, residual projection scaling (`0.02 / sqrt(2L)`), block re-prefill KV-cache, and attention-map extraction.
- **[train.py](train.py)**: Piece-boundary-aware sampler (`BOS`-respecting with 5% unconditional starts), safe window-level pitch transposition (`±5` semitones across `NOTE_ON` and `NOTE_OFF` together), cosine LR schedule with warmup, fused `AdamW` on CUDA, AMP (`fp16` + `GradScaler` / `bf16`), and periodic milestone sampling.
- **[synth.py](synth.py)**: MIDI-to-MP3 rendering via FluidSynth + `FluidR3_GM.sf2` (with an additive NumPy piano synthesizer + Schroeder reverb as automatic fallback).
- **[metrics.py](metrics.py)** & **[analyze.py](analyze.py)**: Krumhansl-Schmuckler tonal consistency, melodic-interval and polyphony Jensen-Shannon divergence against disjoint `<BOS>`-anchored MAESTRO validation windows, MIDI syntax diagnostics (orphan `NOTE_OFF`, repeated `NOTE_ON`), piano-roll plots, and attention-head visualizations.
- **[run_colab.py](run_colab.py)**: Atomic runner for training on Google Colab Pro GPUs (`A100` / `L4` / `T4`) with automatic artifact download, guaranteed VM shutdown, and local MP3 rendering.

## Key Results (MAESTRO v3.0.0)

| Run | Params | Context | Hardware | Tokens Seen | Best Val Loss | Val PPL | `NOTE_ON` Loss | Tonal Corr (KS) | Orphan `NOTE_OFF` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CPU Baseline | 1.82M | 256 (~5.4 s) | Ryzen 5 5500U (6T) | 8.19M | 2.567 | 13.03 | 3.007 | 0.68 ± 0.17 | 13.78% |
| **GPU Final** | **14.27M** | **1,024 (~22.7 s)** | **Tesla T4 (`fp16`)** | **163.84M** | **1.767** | **5.85** | **1.872** | **0.80 ± 0.13** | **0.09%** |
| MAESTRO Real | - | 512 eval | Validation split | - | - | - | - | 0.84 ± 0.10 | 0.00% |

## Quick Start

```bash
# 1. Install dependencies (plus ffmpeg and optionally fluidsynth + soundfont-fluid)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download MAESTRO v3.0.0 into data/maestro-v3.0.0/ and tokenize
python tokenizer.py

# 3. Train locally on CPU (baseline) or on CUDA
python train.py --out-dir out/run_cpu --ctx-len 256 --d-model 192 --n-layers 4 --max-steps 2000 --threads 6

# Or train the 14.27M model on Colab GPU
python run_colab.py --gpus A100,L4,T4

# 4. Generate figures, attention maps, and quantitative metrics
python analyze.py --run-dir out/run_gpu --n-eval-samples 8 --eval-tokens 512 --render-extras
```

## References

- Huang et al. (2018), *Music Transformer: Generating Music with Long-Term Structure*, ICLR 2019 ([arXiv:1809.04281](https://arxiv.org/abs/1809.04281))
- Hawthorne et al. (2019), *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*, ICLR 2019 ([arXiv:1810.12247](https://arxiv.org/abs/1810.12247))
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding* ([arXiv:2104.09864](https://arxiv.org/abs/2104.09864))
- Zhang & Sennrich (2019), *Root Mean Square Layer Normalization*, NeurIPS 2019 ([arXiv:1910.07467](https://arxiv.org/abs/1910.07467))
- Shazeer (2020), *GLU Variants Improve Transformer* ([arXiv:2002.05202](https://arxiv.org/abs/2002.05202))
