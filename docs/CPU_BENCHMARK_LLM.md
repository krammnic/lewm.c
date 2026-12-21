# Benchmark the generated CPU kernels

This change targets `krammnic/lewm.c` at commit `51a9942`. Use a native shell on the target machine. Run one training process at a time. Return raw logs and per-binary median milliseconds per optimizer step.

## Apply and verify

```sh
git apply --check /path/to/lewm-cpu-kernels.patch
git apply /path/to/lewm-cpu-kernels.patch
uname -sm
cc --version
```

On Apple Silicon, `uname -m` should report `arm64`. Use Apple Clang and Python 3.12 or later. Record the Mac model, chip and `sw_vers`. Build the four native CPU variants and run the differential checks.

```sh
make check_cpu_opt CPU_TUNE_MODEL=lewm
make train_lewm train_lewm_blas train_lewm_blas_opt
./train_lewm_opt --model lewm --plan
./train_lewm_blas_opt --model lewm --plan
```

`train_lewm_blas` uses Apple Accelerate on macOS and defaults to OpenBLAS on Linux. `train_lewm_blas_opt` keeps the same BLAS and enables generated pixel preparation. `train_lewm_opt` uses its own FP32 GEMM and generated pixel preparation. `cpu_gemm=neon-…` confirms a selected Arm kernel; `cpu_gemm=avx2-…` confirms an x86 kernel. `cpu_gemm=scalar` is a valid tuning result. Save the `CPU tune` line or the first line of `dist/cpu/serial/lewm_gemm_selected.h`.

## Run sequentially

Run this block from the repository root in Bash. It rotates the order across repeats and writes one log per run. Use the same power mode and input throughout. `demo.bin` is synthetic data and turns these runs into a throughput test. Set `MODEL=tiny BATCH=8 STEPS=300 WARMUP=30` for an additional tiny run. Tune for `tiny` separately with `make train_lewm_opt CPU_TUNE_MODEL=tiny` if that workload matters.

```bash
set -euo pipefail
model=${MODEL:-lewm}
batch=${BATCH:-2}
steps=${STEPS:-12}
warmup=${WARMUP:-2}
bins=(train_lewm train_lewm_opt train_lewm_blas train_lewm_blas_opt)
mkdir -p dist
out=$(mktemp -d "dist/cpu-benchmark-$model.XXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
printf 'model,binary,repeat,ms_per_step\n' > "$out/summary.csv"
for ((repeat=0; repeat<3; repeat++)); do
    for ((slot=0; slot<${#bins[@]}; slot++)); do
        bin=${bins[(repeat+slot)%${#bins[@]}]}
        log="$out/$bin-$repeat.log"
        "./$bin" --model "$model" --data demo.bin --batch "$batch" --seed 3072 \
            --steps "$steps" --warmup "$warmup" --val 0 --log "$steps" > "$log" 2>&1
        timing=$(sed -n 's/.* ms\/step=\([^ ]*\).*/\1/p' "$log")
        [[ -n $timing ]]
        printf '%s,%s,%s,%s\n' "$model" "$bin" "$repeat" "$timing" >> "$out/summary.csv"
    done
done
python3 - "$out/summary.csv" <<'PY'
import csv
import statistics
import sys
from collections import defaultdict

values = defaultdict(list)
with open(sys.argv[1]) as stream:
    for row in csv.DictReader(stream):
        values[row['binary']].append(float(row['ms_per_step']))
for binary, samples in values.items():
    print(binary, f'{statistics.median(samples):.3f} ms/step', samples)
PY
printf 'Logs in %s\n' "$out"
```

Report the compiler and OS, `cpu_gemm`, all samples, and medians. Compare `train_lewm_blas_opt` with `train_lewm_blas` to isolate pixel specialization. Compare `train_lewm_opt` with both the standalone C and Accelerate builds. Keep the 1-thread series separate from threaded measurements. Library environment variables request a thread limit, and the actual internal scheduling depends on the BLAS implementation.

On Linux with OpenMP, use `make train_lewm_omp train_lewm_opt_omp CPU_TUNE_THREADS=4`, then repeat with just those binaries and `OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE`. macOS needs a separately installed OpenMP toolchain for these optional targets. The native serial and Accelerate series use ordinary Apple Clang.
