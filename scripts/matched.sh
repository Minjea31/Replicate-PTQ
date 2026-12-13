#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1
"$PYTHON" -Bu -m rptq.replicate_eval qwen05 --bits 3 --tag matched --methods affine10 affine40 hybrid dash --tasks 192 --windows 48 --seeds 17427 20731 60913
