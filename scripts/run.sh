#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1
PYTHON=${PYTHON:-python}
mkdir -p .cache data/results
nvcc -arch=sm_86 --fmad=false -shared -Xcompiler -fPIC kernels/round.cu -o .cache/rptq.so
for model in qwen05 qwen15; do
 "$PYTHON" -Bu -m rptq.replicate_eval "$model"
done
for model in qwen05 qwen15; do
 "$PYTHON" -Bu -m rptq.replicate_eval "$model" --seeds 20731 60913 --methods feature global uniform dense10
done
"$PYTHON" -Bu -m rptq.replicate_bench
"$PYTHON" -Bu -m rptq.replicate_eval qwen05 --cal_windows 64 --methods dense10 uniform global feature
