#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
musa_home=${MUSA_HOME:-/usr/local/musa}
mate_data=${MATE_DATA_DIR:-}
if [[ -z "$mate_data" ]]; then
    mate_data=$("${PYTHON:-python3}" - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("mate")
if spec is None or spec.origin is None:
    raise SystemExit("Install Mate or set MATE_DATA_DIR to the installed mate/data path")
print(Path(spec.origin).parent / "data")
PY
)
fi

mkdir -p -- "$1"
output_dir=$(cd -- "$1" && pwd)
scratch=$(mktemp -d "$output_dir/.megamhc-build.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

common=(
    --offload-arch=mp_31 -Od3 -O2 -DNDEBUG -fno-strict-aliasing
    -std=c++17 -fPIC -shared -I"$source_dir"
    -I"$mate_data/include" -I"$mate_data/mutlass/include" -I"$mate_data/csrc"
    -x musa
    -DMEGAMHC_COOPERATIVE_VECTOR_TAIL=1 -DMEGAMHC_COOPERATIVE_COMPACT_GRID=1
    -DMEGAMHC_COOPERATIVE_TRIPLET_TAIL=1
    -DMEGAMHC_POST_VECTOR_ELEMENTS=8 -DMEGAMHC_TAIL_VECTOR_ELEMENTS=8
    -DMEGAMHC_TRIPLET_RMS_ACCUMULATORS=2
    -DMEGAMHC_T512_PROJECTION_K=64 -DMEGAMHC_T512_SCALAR_SQSUM=1
)
# Keep the driver dependency even when mcc places libraries before its
# generated host objects. The Tensor Descriptor API lives in libmusa.
link_flags=(
    -L/usr/lib/x86_64-linux-gnu -Wl,--no-as-needed -lmusa -Wl,--as-needed
    -L"$musa_home/lib" -lmusart "-Wl,-rpath,$musa_home/lib" -Wl,-z,defs
)
range_tuning=(
    -DMEGAMHC_RANGE_TILE_M=32 -DMEGAMHC_RANGE_SPLIT_K=16
    -DMEGAMHC_RANGE_PROJECTION_K=64 -DMEGAMHC_RANGE_MIN_BLOCKS=1
    -DMEGAMHC_RANGE_UPPER_SPLIT_K=8
    -DMEGAMHC_RANGE_GRAPH_BRIDGES=1 -DMEGAMHC_RANGE_GRAPH_104_120_K128=1
    -DMEGAMHC_RANGE_GRAPH_272_288_SPLIT_MAJOR=1 -DMEGAMHC_RANGE_GRAPH304_S12=1
    -DMEGAMHC_RANGE_GRAPH464_SPLIT_MAJOR=1 -DMEGAMHC_RANGE_EAGER_1028=1
    -DMEGAMHC_RANGE_EAGER_2048=1 -DMEGAMHC_RANGE_EAGER_3076=1
    -DMEGAMHC_RANGE_EAGER_3805=1 -DMEGAMHC_RANGE_EAGER_3805_NATIVE_BF16_PACK=1
    -DMEGAMHC_RANGE_EAGER_4100=1 -DMEGAMHC_RANGE_EAGER_UPPER_PREFETCH_X=1
    -DMEGAMHC_RANGE_EAGER_13021_NATIVE_BF16_PACK=1
)

fixed=libmp31_megamhc_fixed.so
range=libmp31_megamhc_range.so
"$musa_home/bin/mcc" "${common[@]}" "$source_dir/launch_cooperative.mu" \
    "${link_flags[@]}" -o "$scratch/$fixed"
"$musa_home/bin/mcc" "${common[@]}" "${range_tuning[@]}" \
    "$source_dir/launch_cooperative.mu" "${link_flags[@]}" -o "$scratch/$range"
mv -- "$scratch/$fixed" "$scratch/$range" "$output_dir/"
