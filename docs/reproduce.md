# Reproducing Replicate-PTQ

Run commands from the repository root. The recorded measurements used an RTX 3070 Laptop GPU, Python 3.10, PyTorch 2.1.2+cu121 and CUDA 12.1. The scripts target compute capability 8.6. Replaying model experiments replaces matching result files, so use a separate working copy.

## 1. Inspect the archived data

Install the two packages in [requirements-report.txt](../requirements-report.txt). Run `make figures` or execute the following directly.

```bash
python scripts/check_results.py
python scripts/validate_results.py
python scripts/report.py
```

The validators check evaluation identity, input coverage, per-window NLL, response counts and matched W3 reruns. The last two scripts regenerate tables and figures. PDF metadata can differ between builds. The 10,000-draw paired intervals resample windows or examples after averaging matched seeds. They do not account for selecting the calibration seeds or multiple testing.

## 2. Install the runtime

Use a fresh environment with a CUDA toolkit containing nvcc. The report-only environment requires neither PyTorch nor this toolkit.

```bash
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
make test
```

## 3. Prepare local assets

See [inputs.py](../rptq/inputs.py) for checkpoint IDs, exact revisions and file names. The shell entry points run Hugging Face offline. Before using them, populate your local cache for the models and corpora you plan to evaluate. Only download models you are authorized to use.

```bash
python - <<'PY'
from rptq.inputs import where, corpus, stories
for key in ("qwen05", "qwen15", "mistral"):
    print(where(key))
for split in ("validation", "test"):
    print(split, len(corpus(split)))
print("stories", len(stories()))
PY
```

- Alternatively place safetensors, tokenizer files and config under `.cache/checkpoints/{qwen05,qwen15,mistral}`. Override the parent via `RPTQ_CHECKPOINTS`.
- Set `LAMBADA_JSONL` to the English test file [lambada_test_en.jsonl](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4/data). The evaluator verifies the file SHA-256. Each row must have a text field.
- For the TinyText experiment, set `TINYLLAVA_DIR` to a TinyLLaVA-1.5B folder with the Llama tokenizer and sharded safetensors. Compare [shard checksums](../data/tinytext.sha256). This experiment uses only text layers.
- WikiText-2 validation supplies calibration windows. WikiText-2 test and TinyStories validation supply scoring windows. Neither is the full benchmark split. The LAMBADA score requires exact top-1 agreement across the suffix under teacher forcing.

## 4. Run on GPU

```bash
bash scripts/run.sh
bash scripts/validate.sh
make figures
```

The first entry point builds the W4 solver, runs Qwen controls and benchmarks identical curvature matrices. The second builds W3 and W4 solvers plus packed decoding, then runs external controls, transfer and matched-grid comparisons. It fetches pinned AWQ code if missing. To test only a single model, use the following minimal command.

```bash
mkdir -p .cache
nvcc -arch=sm_86 --fmad=false -shared -Xcompiler -fPIC kernels/round.cu -o .cache/rptq.so
nvcc -DLIMIT=4 -arch=sm_86 --fmad=false -shared -Xcompiler -fPIC kernels/round.cu -o .cache/rptq3.so
python -m rptq.replicate_eval qwen05 --bits 3 --methods hybrid --windows 48 --tasks 192 --tag smoke
```

The recorded seed 17427 gave Wiki PPL 76.9341, Stories PPL 27.9775 and 43/192 correct. Rounding can amplify small differences across devices and libraries.

## 5. Read the logs

- [Main](../data/results) and [extended](../data/validation) JSON include held-out losses, item correctness and sample provenance. Each layer's method array records fit seconds, peak allocated MiB during fit and retention statistics. Signed-grid payload fields are for the base grid only. Use [validation_summary.csv](../data/validation_summary.csv) for method-specific theoretical budgets.
- Fit excludes checkpoint I/O, common grid preparation, evaluation and packing. [solver.json](../data/solver.json) uses milliseconds and incremental peak MiB. [decode.json](../data/decode.json) contains per-trial milliseconds per token. The packed W4 benchmark excludes prefill and sampling, uses 64 prefix tokens and 32 fixed continuation steps, and rotates execution order over 3 warmups and 12 timed trials.
- The affine controls share a budget and scale rule. Upstream quantized blocks can change later grids. DASH-Q is an implementation of Algorithm 1 with nine iterations, ridge 0.01, no extra smoothing update and G128 even for W3. AWQ search uses eight reindexed positions per window and clipping on 128 inputs. These constrained runs are not official benchmark reproductions.

## Credits

The project is extracted from [int4-matrix-decomposition](https://github.com/Minjea31/int4-matrix-decomposition), local revision e209456. Layout references include [GPTQ](https://github.com/IST-DASLab/gptq), [LLM-AWQ](https://github.com/mit-han-lab/llm-awq) and [FlashAttention](https://github.com/Dao-AILab/flash-attention).

The optional [AWQ fetcher](../scripts/fetch_awq.sh) retrieves source and the MIT license from [MIT HAN Lab, revision d6e797a](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61), copyright 2023 MIT HAN Lab. It removes the unused ScaledActivation import for the Qwen pseudo-quantization path. Third-party code stays in the local cache.

For typesetting install Tectonic and Noto Serif/Sans CJK KR, place cvpr.sty from the [CVPR author kit](https://github.com/cvpr-org/author-kit) in paper/, then run `bash paper/build.sh`. The papers are research drafts. Numerical prose refers to the archived runs.
