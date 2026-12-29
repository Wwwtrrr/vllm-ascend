#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN environment before building}"
output=../../vllm_ascend/worker/v2/spec_decode/libleagle_rope.so
tmp=$(mktemp "$output.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-2201 -O2 -std=c++17 -fPIC -shared \
    -I"$ASCEND_HOME_PATH/$(uname -m)-linux/asc" -I"$ASCEND_HOME_PATH/include" \
    -DHEAD_TILE=8 -DSLOTS=1 qk_rope.asc -L"$ASCEND_HOME_PATH/lib64" \
    -lascendcl -lascendc_runtime -o "$tmp"
mv -f -- "$tmp" "$output"
