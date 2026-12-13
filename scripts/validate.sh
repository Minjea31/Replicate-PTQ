#!/bin/bash
set -eu
export PYTHON=${PYTHON:-python}
export HF_HUB_OFFLINE=1
mkdir -p .cache data/validation data/results
build(){ nvcc -arch=sm_86 -shared -Xcompiler -fPIC "$@"; }
build --fmad=false kernels/round.cu -o .cache/rptq.so
build -DLIMIT=4 --fmad=false kernels/round.cu -o .cache/rptq3.so
build kernels/gemv.cu -o .cache/rdecode.so
if [ ! -f .cache/awq_reference/LICENSE ]; then bash scripts/fetch_awq.sh; fi
run(){ "$PYTHON" -Bu -m rptq.replicate_eval "$@"; }
run mistral --windows 32 --tasks 96 --methods dense10 global
run tinytext --tag family --windows 32 --tasks 96 --methods dense10 global
bash scripts/extend.sh
"$PYTHON" -Bu -m rptq.packed_validation
run mistral --tag repeat --seed 20731 --windows 64 --tasks 384 --methods dense10 global
bash scripts/matched.sh
"$PYTHON" scripts/validate_results.py
