#!/bin/bash
set -eu
cd "$(dirname "$0")"
for lang in KO EN; do
 tectonic "$lang.tex"
done
