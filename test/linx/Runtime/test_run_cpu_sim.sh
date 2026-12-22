#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Exercise runner artifact isolation with a stub emitter and the real C++ compiler.
set -euo pipefail
runtime="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(mktemp --directory)"
trap 'rm -rf -- "$root"' EXIT
fixture="$root/test/linx/Runtime"
mkdir -p "$root/scripts" "$root/output" "$fixture/config" "$fixture/vadd"
cp "$runtime/../../../scripts/run_linx_cpu_sim.py" "$root/scripts/"
python3 - "$runtime/config/cpu-sim.json" > "$fixture/config/cpu-sim.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    config = json.load(source)
config["cases"] = {"vadd": config["cases"]["vadd"]}
json.dump(config, sys.stdout)
PY

cat > "$fixture/vadd/main.cpp" <<'CPP'
#include "generated.cpp"
#include <cstdio>
int main()
{
    if (kernel() != 42) {
        std::fputs("unexpected kernel result\n", stderr);
        return 1;
    }
    return 0;
}
CPP
cat > "$root/ptoas" <<'SH'
#!/usr/bin/env bash
set -eu
if [[ "$1" == "--version" ]]; then
    echo "fixture emitter"
    exit 0
fi
cp "$2" "$4"
SH
chmod 700 "$root/ptoas"
runner=(python3 "$root/scripts/run_linx_cpu_sim.py" --ptoas "$root/ptoas"
        --pto-isa-root "$root" --cxx "${CXX:-g++-15}" --output-dir "$root/output")

# The old README left executables directly under the output directory.
echo "legacy executable" > "$root/output/vadd"
echo 'int kernel() { return 42; }' > "$fixture/vadd/kernel.pto"
"${runner[@]}"
grep -qx 'legacy executable' "$root/output/vadd"

# A previous correct kernel must not hide a newly generated wrong result.
cp "$fixture/vadd/kernel.pto" "$fixture/vadd/generated.cpp"
echo 'int kernel() { return 41; }' > "$fixture/vadd/kernel.pto"
if "${runner[@]}" > "$root/negative.log" 2>&1; then
    echo "The stale generated.cpp hid the wrong result" >&2
    exit 1
fi
grep -Fxq 'unexpected kernel result' "$root/negative.log" || { cat "$root/negative.log" >&2; exit 1; }
grep -Fxq 'int kernel() { return 42; }' "$fixture/vadd/generated.cpp"
echo "PASS: legacy output preserved and stale generated.cpp ignored"
