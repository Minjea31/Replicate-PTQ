![Replicate-PTQ](docs/banner.svg)

<div align="center">

[![Snapshot](https://img.shields.io/badge/research%20archive-v1.0.0-147e75)](https://github.com/Minjea31/Replicate-PTQ/releases/tag/v1.0.0)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-e95731)](requirements.txt)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-578a17)](kernels)
[![Calibration](https://img.shields.io/badge/calibration-128%20positions-325ca6)](docs/reproduce.md)

**[Paper · English](paper/EN.pdf)  ·  [논문 · 한국어](paper/KO.pdf)  ·  [한국어 소개](README.ko.md)  ·  [Reproduce](docs/reproduce.md)  ·  [Measurements](data/validation_summary.csv)**

</div>

Can we tell which channel relationships will survive a change of calibration text? **Replicate-PTQ** estimates that reliability from four disjoint sequence folds. It uses the estimate during weight rounding and stores no additional inference module.

This repository preserves the code, measurements and research drafts for one study. The manuscripts have not been peer reviewed.

## What held up?

- **W3 quality.** On Qwen2.5-0.5B, pooled shrinkage reduced WikiText-2 perplexity by **11.09%** and TinyStories perplexity by **12.34%** versus matched affine GPTQ. Both reductions held in all three calibration runs. Last-word accuracy fell by 1.04 percentage points on average.
- **W4 preparation.** On Mistral-7B, the measured fitting stage took **10.46 s** versus **73.13 s** in the larger evaluation. WikiText-2 moved in opposite directions across the two runs.
- **Serving.** Packed W4 decoding reached **84.07 tokens/s** versus **83.86** for GPTQ and **93.07** for FP16. The custom kernel showed no meaningful decoding advantage.

## How it works

![Split sequences, estimate reliability, shrink off-diagonals, then round in blocks](paper/concept.png)

1. **Split by sequence.** Keep the eight sampled positions from a window together. Estimate how consistently each row of the standardized second moment repeats across folds.
2. **Shrink the noisy terms.** Pooled computes one retention coefficient per shared projection input. Feature computes one per channel. Both preserve measured diagonal energy before damping.
3. **Round in token space.** Eliminate future columns with a Schur complement, then round groups of 128. When the number of sampled positions is small compared with layer width, this avoids a large dense inverse.

$$
G=X^\top X/N,\qquad
H_{ij}=\begin{cases}G_{ii}+\epsilon&i=j\\
\sqrt{\lambda_i\lambda_j}\,G_{ij}&i\ne j.\end{cases}
$$

The conditional updates agree with dense GPTQ for the same metric in exact arithmetic. On real Qwen weights, finite precision changed [205 Q codes and 41 down-projection codes](data/solver.json).

## Matched W3 experiment

Qwen2.5-0.5B · 3.25 bits per decoder weight · 48 windows per corpus · 192 last-word examples · 3 seeds

| Rounding on the affine grid | Wiki PPL ↓ | Stories PPL ↓ | LAMBADA ↑ | Fit ↓ | Peak ↓ |
|:---|---:|---:|---:|---:|---:|
| Diagonal regression | 117.50 | 42.22 | 14.76% | **1.25 s** | **177 MiB** |
| GPTQ, 10% damping | 103.15 | 35.21 | 21.35% | 4.42 s | 509 MiB |
| Fixed retention 0.4 | 102.43 | 35.82 | **22.92%** | 3.01 s | 188 MiB |
| **Pooled** | **91.71** | **30.86** | 20.31% | 3.05 s | 188 MiB |

The grid uses one FP16 scale and one FP16 offset per group. The reported PPL is the exponential of mean token loss. Timing covers fitting only. See [per-seed results](data/validation_summary.csv) and [paired intervals](data/validation_ci.csv).

![Paired intervals for transfer and low-bit tests](paper/validation.png)

<details>
<summary><b>W4 transfer, controls and limitations</b></summary>

| Model | Wiki PPL change | Stories PPL change | Fit speedup |
|:---|---:|---:|---:|
| Qwen2.5-0.5B | −4.01% | −2.22% | 1.99× |
| Qwen2.5-1.5B | −1.55% | −0.33% | 4.68× |
| TinyLLaVA language decoder | −7.07% | −4.08% | 2.26× |
| Mistral-7B A | +0.65% | −1.64% | 6.76× |
| Mistral-7B B | −0.98% | −2.54% | 6.99× |

Signed W4 uses 4.125 bits per affected weight. The baseline is our matched GPTQ implementation with 10% damping. Qwen rows aggregate three seeds. Mistral A and B differ in seed and sample size. TinyLLaVA was tested on text only. A fixed coefficient beat the automatic estimate on some Qwen settings. At 512 calibration positions the 0.5B fitting speedup narrowed to 1.17×.

The bootstrap intervals condition on the selected calibration seeds. W3 transfer to larger families remains open. The constrained AWQ and DASH-Q comparisons differ from their published configurations.

</details>

## Rebuild the evidence

No GPU or model downloads are required to check the recorded runs and regenerate plots. Use Python 3.10 or 3.11.

```bash
git clone https://github.com/Minjea31/Replicate-PTQ.git
cd Replicate-PTQ
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-report.txt
make figures
```

For the GPU experiment and CPU unit tests, follow the [reproduction guide](docs/reproduce.md).

| Start here | Contents |
|---|---|
| [Curvature estimator](rptq/replicate_curvature.py) | Fold statistics and conditional solver |
| [Model evaluation](rptq/replicate_eval.py) | Layer streaming and held-out scoring |
| [Controls](rptq/extra_ptq.py) | Affine grid fitting and AWQ adapter |
| [CUDA](kernels) · [Decode benchmark](rptq/packed_validation.py) | Rounding and packed matrix-vector multiplication |
| [Data](data) · [Tests](tests) | Per-window losses, last-word outcomes and invariants |
| [Paper](paper) | English and Korean manuscripts, LaTeX and figures |

## References and reuse

The study builds on [GPTQ](https://arxiv.org/abs/2210.17323), [covariance shrinkage](https://strimmerlab.github.io/publications/journals/shrinkcov2005.pdf), [DASH-Q](https://arxiv.org/abs/2604.13806) and [AWQ](https://arxiv.org/abs/2306.00978). See [implementation notes and third-party credits](docs/reproduce.md#credits). Use [CITATION.cff](CITATION.cff) to cite this archived software. No model weights or source corpora are included.
