#!/usr/bin/env bash
# Run from the repository root. The packed file must contain 224px source frames.
set -euo pipefail
data=${1:?pass packed Push-T input}
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvcc --version
sha256sum src/train_lewm.c src/train_lewm.cu "$data"
libs=-lcublas
cu13=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13
if [[ ! -f /usr/local/cuda/include/cublas_v2.h && -f $cu13/include/cublas_v2.h ]]; then
    libs="-I$cu13/include -L$cu13/lib -Xlinker=-rpath -Xlinker=$cu13/lib -l:libcublas.so.13"
fi
arch=${ARCH:-sm_90}
hopper=()
if [[ $arch == sm_90 || $arch == sm_90a ]]; then hopper=(train_lewm_hopper); fi
make -j3 ARCH="$arch" CUDA_LIBS="$libs" cuda train_lewm "${hopper[@]}"
failed=0
for exe in train_lewm train_lewm_native train_lewm_cuda; do
    python3 -u scripts/verify.py "./$exe" "$data" --batch 8 --dropout 0.1 || failed=1
done
python3 -u scripts/verify.py ./train_lewm_native "$data" --model lewm --batch 4 --dropout 0.1 || failed=1
python3 -u scripts/verify.py ./train_lewm_cuda "$data" --model clean --batch 4 || failed=1
for exe in train_lewm_fp16 train_lewm_native_fp16 train_lewm_tf32; do
    python3 -u scripts/verify.py "./$exe" "$data" --model clean --batch 32 --mixed || failed=1
done

for exe in train_lewm_native_fp16 "${hopper[@]}" train_lewm_fp16; do
    python3 -u scripts/verify.py "./$exe" "$data" --model lewm --batch 32 --dropout 0.1 --mixed || failed=1
done

tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/init.bin" "$tmp/portable" "$tmp/hopper"; rmdir -- "$tmp"' EXIT
if (( ${#hopper[@]} )); then
    # 7 x 4 x 257 tokens leaves a partial tile in both directions.
    edge=(--data "$data" --model lewm --batch 7 --steps 1 --val 0)
    ./train_lewm_native_fp16 "${edge[@]}" --trace "$tmp/portable"
    ./train_lewm_hopper "${edge[@]}" --trace "$tmp/hopper"
    python3 - "$tmp" <<'PY'
from pathlib import Path
import sys
import numpy as np
from scripts.verify import reference

# The last field in a training trace is the FP32 parameter gradient.
n = sum(p.numel() for p in reference("lewm").parameters())
a, b = [np.fromfile(Path(sys.argv[1]) / name, "<f4")[-n:] for name in ("portable", "hopper")]
error = np.linalg.norm(a - b) / np.linalg.norm(a)
print(f"partial_tile_relative_l2={error:.6g}")
assert len(a) == len(b) == n and error < 0.003
PY
fi

# Use identical weights, window order and LR schedule across the timed runs.
python3 -u scripts/torch_bench.py "$data" "$tmp/init.bin"
sha256sum "$tmp/init.bin"
args=(--data "$data" --batch 128 --model lewm --steps 60 --warmup 10 --log 60 --val 2 --load "$tmp/init.bin")
for exe in train_lewm_native train_lewm_cuda train_lewm_tf32 train_lewm_native_fp16 "${hopper[@]}" train_lewm_fp16; do
    "./$exe" "${args[@]}"
done
LEWM_NO_FLASH=1 ./train_lewm_fp16 "${args[@]}"
LEWM_PROFILE=1 ./train_lewm_fp16 "${args[@]}"
echo "parity_failures=$failed"
exit "$failed"
