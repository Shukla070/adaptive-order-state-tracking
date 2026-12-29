#!/usr/bin/env bash
# Add our model to a YAIB checkout: bash work/yaib/install.sh ~/ext/YAIB   (adds three files, changes none of theirs)
set -euo pipefail
Y="${1:?path to the YAIB checkout}"; H="$(cd "$(dirname "$0")" && pwd)"
cp "$H/deltaproduct.py" "$H/../boxes_lib.py" "$Y/icu_benchmarks/models/dl_models/"
cp "$H/DeltaProduct.gin" "$Y/configs/prediction_models/"
echo "installed DeltaProduct in $Y"
