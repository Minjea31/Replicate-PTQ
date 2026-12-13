#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1
run(){ "$PYTHON" -Bu -m rptq.replicate_eval "$@"; }
run qwen05 --bits 3 --tag low --methods dense10 global dash hybrid --tasks 192 --windows 48
run qwen05 --tag controls --methods fixed20 fixed40 fixed60 dash hybrid awq
