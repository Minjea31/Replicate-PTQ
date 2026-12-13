#!/bin/bash
set -eu
rev=d6e797a42b9ef7778de8ee2352116e0f48a78d61
dest=.cache/awq_reference
mkdir -p "$dest"/{quantize,utils}
for file in quantize/auto_scale.py quantize/auto_clip.py quantize/quantizer.py utils/module.py; do
 curl --retry 2 -fsSL "https://raw.githubusercontent.com/mit-han-lab/llm-awq/$rev/awq/$file" -o "$dest/$file"
done
curl --retry 2 -fsSL "https://raw.githubusercontent.com/mit-han-lab/llm-awq/$rev/LICENSE" -o "$dest/LICENSE"
# The inference extension is unnecessary for pseudo quantization of Qwen2.
sed -i '/^from .qmodule import ScaledActivation/d' "$dest"/quantize/{auto_scale,quantizer}.py
