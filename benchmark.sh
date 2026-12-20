#!/usr/bin/env bash
# Run from this directory. The packed file must contain 224px source frames.
set -euo pipefail
data=${1:?pass packed Push-T input}
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvcc --version
sha256sum train_lewm.c train_lewm.cu "$data"
libs=-lcublas
cu13=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13
if [[ ! -f /usr/local/cuda/include/cublas_v2.h && -f $cu13/include/cublas_v2.h ]]; then
    libs="-I$cu13/include -L$cu13/lib -Xlinker=-rpath -Xlinker=$cu13/lib -l:libcublas.so.13"
fi
make -j3 ARCH="${ARCH:-sm_90}" CUDA_LIBS="$libs" cuda train_lewm
failed=0
for exe in train_lewm train_lewm_native train_lewm_cuda; do
    python3 -u verify.py "./$exe" "$data" --batch 8 --dropout 0.1 || failed=1
done
python3 -u verify.py ./train_lewm_native "$data" --model lewm --batch 4 --dropout 0.1 || failed=1
python3 -u verify.py ./train_lewm_cuda "$data" --model clean --batch 4 || failed=1
for exe in train_lewm_fp16 train_lewm_native_fp16 train_lewm_tf32; do
    python3 -u verify.py "./$exe" "$data" --model clean --batch 32 --mixed || failed=1
done

python3 -u verify.py ./train_lewm_native_fp16 "$data" --model lewm --batch 32 --dropout 0.1 --mixed || failed=1

# Use identical weights, window order and LR schedule across the timed runs.
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/init.bin"; rmdir -- "$tmp"' EXIT
python3 -u torch_bench.py "$data" "$tmp/init.bin"
args=(--data "$data" --batch 128 --model lewm --steps 60 --warmup 10 --log 60 --val 2 --load "$tmp/init.bin")
for exe in train_lewm_native train_lewm_cuda train_lewm_tf32 train_lewm_native_fp16 train_lewm_fp16; do
    "./$exe" "${args[@]}"
done
LEWM_NO_FLASH=1 ./train_lewm_fp16 "${args[@]}"
LEWM_PROFILE=1 ./train_lewm_fp16 "${args[@]}"
echo "parity_failures=$failed"
exit "$failed"
