# lewm.c implementation notes

See the [quick start](../README.md) to run the trainers. Both programs take the same flags
and read the same files. Python is optional once the data has been packed.

## Builds

Make targets build the same two sources. `make -j3 ARCH=sm_90 cuda` builds the portable
GPU targets. Add `train_lewm_hopper` to build the specialized H100 executable too.

| Target | Arithmetic | Optional library |
|---|---|---|
| `train_lewm` | C FP32, single thread | None |
| `train_lewm_omp` | C FP32, multiple threads | OpenMP |
| `train_lewm_blas` | C FP32 | Accelerate on macOS, OpenBLAS on Linux |
| `train_lewm_native` | CUDA FP32 | None |
| `train_lewm_native_fp16` | CUDA FP16 tensor cores with FP32 accumulation | None |
| `train_lewm_hopper` | Hopper FP16 tensor cores with FP32 accumulation | None |
| `train_lewm_cuda` | CUDA FP32 | cuBLAS |
| `train_lewm_tf32` | CUDA TF32 GEMMs | cuBLAS |
| `train_lewm_fp16` | CUDA FP16 tensor cores with FP32 accumulation | cuBLAS |

The portable FP16 build targets Ampere and newer. The Hopper build targets `sm_90a`
and was tested with CUDA 13.0. Its complete build command is

```sh
nvcc -O3 -std=c++17 -lineinfo -gencode arch=compute_90a,code=sm_90a \
  -DFP16 -DHOPPER src/train_lewm.cu -o train_lewm_hopper
```

The cuBLAS build substitutes library calls for matrix multiplications. The attention
fast path, loss, optimizer and remaining kernels stay in the same file. No cuDNN, CUTLASS,
Triton, Python or PyTorch runtime is needed to train.

The OpenMP target defaults to `-fopenmp`. With Apple Clang and Homebrew's `libomp` installed, use

```sh
omp=$(brew --prefix libomp)
make train_lewm_omp OMPFLAGS="-Xpreprocessor -fopenmp -I$omp/include -L$omp/lib -lomp"
```

## Push-T format

Both trainers resize source images bilinearly if needed. The public dataset contains
2,336,736 frames at 224×224. Push-T data preparation only needs the packages listed in
[requirements.txt](../requirements.txt).

`pack.py` checks episode boundaries, monotonic steps and separation of demonstrations by initial
state. It uses a supplied split or reserves 10% of groups with split seed 0. Statistics come from
the source file or all finite source actions before subsampling. Windows have 20 source steps.
Each sample uses RGB at offsets 0, 5, 10 and 15 and the first 15 two-dimensional actions grouped
into three vectors of length 10. Training and validation draw seeded windows with replacement.

The little-endian `PUSHT01` header occupies 80 bytes. It stores the magic with a trailing NUL,
four uint32 values (side, rows, train count, validation count), four FP32 values (two means and two
standard deviations), a SHA-256 digest of the first 40 bytes and the payload, and eight reserved
bytes. Then come uint32 training and validation window offsets, FP32 actions and uint8 NHWC RGB.
The trainer checks lengths and sampled indices. It uses the stored digest for resume identity
without rereading the entire file to verify the hash.

## What runs

| `--model` | Parameters | Configuration |
|---|---:|---|
| `lewm` | 18,034,478 | [Released LeWM](https://huggingface.co/quentinll/lewm-pusht) action embedder 10 → 10 → 768 → 192, encoder LayerNorm epsilon 1e-12 |
| `clean` | 17,917,440 | Alternative action MLP 10 → 192 → 192, epsilon 1e-5 |
| `tiny` | 72,000 | 32×32, 8×8 patches, width 32, two blocks each, 64 directions |

Both full shapes use a 12-block ViT with width 192, three heads and 14×14 patches, CLS pooling,
BatchNorm projectors and a six-block causal predictor conditioned with AdaLN-zero. It has 16 heads
of width 64 and MLP width 2048. The training loss is next-latent MSE plus 0.09 times per-frame
SIGReg over 1,024 random directions and 17 quadrature points. The gradient flows through both
sides of the prediction loss. AdamW uses β=(0.9, 0.999), weight decay 0.001, global norm clipping
at 1.0, peak LR 5e-5, linear warmup for max(1, floor(steps/20)) steps and cosine decay.
Dropout defaults to 0.1. Use `--help` for flags.

`--warmup` excludes steps from timing only. `--val N` reports prediction MSE over N held-out
batches using BatchNorm running statistics. `--stop` interrupts at a step while preserving the
full schedule. Keep the same shape, data, batch, seed, total steps, LR and dropout when resuming.

```sh
DATA=pusht.bin
./train_lewm --model tiny --data "$DATA" --steps 100 --stop 40 --save run.ckpt
./train_lewm --model tiny --data "$DATA" --steps 100 --resume run.ckpt --save run.ckpt
./train_lewm --model tiny --data "$DATA" --steps 100 --resume run.ckpt --eval --val 20
```

The checkpoint includes FP32 weights, BatchNorm buffers, both Adam moments, step, configuration
and input identity. Only the seed and step are needed to reconstruct the next sample and dropout
masks. GPU atomic reductions can vary slightly across runs. `--load` and `--export` use headerless
FP32 parameters in reference model order followed by the two pairs of running means and variances.
Those files skip optimizer state. `--trace` writes a new diagnostic file for `verify.py`.

## Reference checks

`make check` uses synthetic short episodes for split isolation, window alignment, normalized
actions, truncation detection, checkpoint mismatch rejection, exact CPU resume, read-only
evaluation and the 70B shape calculation. Build `train_lewm_omp` before `make check`
to also compare complete checkpoints from one and four threads on a 65-token input.
The C smoke test passed AddressSanitizer and UndefinedBehaviorSanitizer on real data.

The optional reference uses PyTorch and the packages in
[requirements-verify.txt](../requirements-verify.txt). It loads identical initial weights into both
implementations and perturbs the initially zero AdaLN gates to exercise predictor gradients.
It checks pixels, actions, normalized directions, latents, predictions, loss components and
all parameter gradients against autograd. With `--dropout 0.1`, PyTorch replays each native
predictor mask, including attention. A separate AdamW check gives PyTorch the native gradients
so first-step amplification near zero does not mask an optimizer error. FP32 checks also cover
BatchNorm state. Mixed precision uses a looser aggregate gradient and loss check.

To check the [released model](https://huggingface.co/quentinll/lewm-pusht) in evaluation mode,
use the three-demo `test.bin` from the README and run

```bash
curl -fL -o weights.pt https://huggingface.co/quentinll/lewm-pusht/resolve/main/weights.pt
python3 scripts/verify.py ./train_lewm test.bin --published weights.pt --batch 2
```

The converter verifies the checkpoint's SHA-256 digest and combines the separate query, key
and value projections. On two windows C gave validation MSE 0.004380228 versus PyTorch
0.004380221. The largest prediction difference was 0.00000483 and model state was unchanged.
You can also export the converted parameters for direct use in either trainer.

```bash
python3 - <<'PYTHON'
from pathlib import Path
from scripts.verify import reference, write_model
write_model(reference("lewm", Path("weights.pt")), Path("published.bin"))
PYTHON
./train_lewm --data test.bin --load published.bin --batch 2 --eval --val 1
```

## Throughput and numerical precision

We ran [benchmark.sh](../scripts/benchmark.sh) on an H100 80 GB HBM3 with CUDA 13.0 and
PyTorch 2.11.0+cu130. Each wall-clock measurement covers 50 steps after 10 warmup
updates. Each step includes input selection, preprocessing, forward and backward
passes, clipping and AdamW. The three optimized CUDA FP16 rows use the medians
of three paired runs. The other rows use one run from the benchmark script.

| Backend | ms/step | Windows/s | Frames/s |
|---|---:|---:|---:|
| CUDA only, FP32 | 594.02 | 215.48 | 862 |
| CUDA with cuBLAS, FP32 | 162.00 | 790.13 | 3,160 |
| CUDA with cuBLAS, TF32 | 86.13 | 1,486.15 | 5,945 |
| Eager PyTorch, BF16 autocast | 67.27 | 1,902.70 | 7,611 |
| Eager PyTorch, FP16 autocast | 66.82 | 1,915.68 | 7,663 |
| Portable CUDA only, FP16 | 51.23 | 2,498.72 | 9,995 |
| **Hopper CUDA only, FP16** | **36.28** | **3,528.49** | **14,114** |
| CUDA with cuBLAS, FP16, fused attention disabled | 53.39 | 2,397.37 | 9,589 |
| **CUDA with cuBLAS, FP16** | **34.03** | **3,761.35** | **15,045** |

The benchmark uses `--model lewm`, batch 128 (512 frames), seed 3072 and dropout 0.1.
Initial weights, window order, optimizer settings and schedule match. PyTorch autocast and
native FP16 differ in activation precision. The timed implementations draw their own dropout
masks and projection directions. The three-demo input has two training groups, one validation
group, 369 frames, 239 training windows and 73 validation windows. RGB is GPU resident.
Compilation, packing, initial transfer and validation are excluded. Storage streaming,
`torch.compile`, convergence and planning success are outside this comparison.

Standalone Hopper CUDA reached 1.84× the eager PyTorch FP16 throughput. With cuBLAS,
the ratio was 1.96×. Fused attention reduced FP16 activation and scratch storage
from 13.70 GB to 11.25 GB.

All 11 comparisons against PyTorch passed. Native FP32 CUDA had 0.0552% relative
gradient L2 error at batch 4 with dropout. At batch 32 on LeWM with dropout,
the FP16 errors were 12.68% (portable), **12.68%** (Hopper) and 12.72% (cuBLAS).
Hopper gave MSE 0.19475 versus FP32 0.19272. The separate batch-7 test compares all gradients
between the two standalone FP16 paths with a partial token tile. Their relative L2
difference was 0.0030%.

On the `clean` variant without dropout, the gradient errors were 13.07% (native FP16),
12.77% (cuBLAS FP16) and 4.85% (TF32). A preliminary CUDA/cuBLAS
BF16-activation experiment reached 81.15% error on `clean` and was dropped. Use FP32 to check
numerical changes. The FP16 checks require relative gradient error below 20%, absolute MSE
and SIGReg differences below 0.02 and 0.05, respectively, and a separate optimizer test.

### Repeating the paired GPU comparison

The [measurements](RESULTS.txt) give the execution order, individual step times and
SHA-256 hashes. The older source is the initial release at `0847058`. With the verification
dependencies, `test.bin` and an H100, build both versions and export one initialization.

```bash
make -j3 ARCH=sm_90 train_lewm_native_fp16 train_lewm_hopper train_lewm_fp16
tmp=$(mktemp -d)
git show 0847058:train_lewm.cu > "$tmp/prior.cu"
nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo -DFP16 "$tmp/prior.cu" -o "$tmp/prior"
nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo -DFP16 -DUSE_CUBLAS "$tmp/prior.cu" -lcublas -o "$tmp/prior_blas"
python3 scripts/torch_bench.py test.bin "$tmp/init.bin"
args=(--data test.bin --model lewm --batch 128 --steps 60 --warmup 10 --log 60 --val 2 --load "$tmp/init.bin")
for exe in "$tmp/prior" ./train_lewm_native_fp16 ./train_lewm_hopper "$tmp/prior_blas" ./train_lewm_fp16 \
           ./train_lewm_fp16 "$tmp/prior_blas" ./train_lewm_hopper ./train_lewm_native_fp16 "$tmp/prior" \
           ./train_lewm_hopper "$tmp/prior" ./train_lewm_fp16 ./train_lewm_native_fp16 "$tmp/prior_blas"; do
    "$exe" "${args[@]}"
done
```

### Longer check on 185 demonstrations (initial release)

We packed one replay per demonstration from a 64×64 copy of the training set and resized
it to 224×224 on the GPU. This input differs from the original-resolution data in the
quick start. The split includes all 185 groups.
The native FP16 path took 63.83 ms/step over the first
140 timed steps, then 63.80 ms/step over another 140 after reloading the step-150 checkpoint.
Training loss went from 4.196 to 0.702 by step 300. Validation MSE over 20 batches was
**6.987 at step 150** and **0.3293 at step 300**. The cuBLAS FP16 run took 38.75 ms/step
and finished at 0.3298 validation MSE. The large mid-run deviation merits monitoring in a
longer run. Latent MSE alone cannot establish that the model can solve Push-T. The C
executable loaded both exported weight files for evaluation.

## Performance work

* C uses blocked matrix products, contiguous storage and reverse-pass buffer reuse. OpenMP
  splits large products by output row, assigns entire attention heads to workers and
  parallelizes pixel conversion, GELU and residual additions. Each output keeps the same
  reduction order. AdamW runs serially.
* The portable CUDA kernels use tiled FP32 products or FP16 tensor-core MMA with double-buffered
  asynchronous copies. The FP16 kernels gather output fragments in shared memory for aligned
  16-byte writes. Weight gradients split the reduction across blocks. Master parameters,
  parameter gradients and optimizer state stay in FP32. FP16 uses fixed loss scaling by 256.
* On Hopper, one warp group computes a 64×192 tile with WGMMA. The Tensor Memory Accelerator
  (TMA) streams 64×64 boxes into two shared-memory buffers. A partial tile at the end of the
  sequence gets zero padding on load. The kernel applies the QKV bias before storing the
  result. Small or incompatible products use the portable kernels.
* The published action embedder shifts later weights by 110 elements. Padding the FP16
  compute copy restores alignment for tensor cores. The file layout stays unchanged.
  The two inputs of each encoder residual sum share their incoming gradient until the
  projection has consumed it.
* The projector keeps its first linear output in FP32 through BatchNorm centering.
  Fused bias additions stay in FP32 until the GELU or residual result is stored.
  This preserves small differences between features during normalization.
* The FP16 encoder has fused attention forward and backward kernels specialized for 257 tokens
  and 64 channels per head. They overlap asynchronous tile loads with register work and
  reconstruct probabilities in the backward pass. In the last block only CLS needs a query.
  Every patch still contributes keys, values and gradients. The small causal attention uses
  a warp per history and head. CUDA Graphs replay the fixed forward and backward passes.
* RGB stays on the GPU if it fits with headroom. Otherwise the executable gathers a batch from
  the mapped file on the host. `LEWM_STREAM=1` forces that path. Set `LEWM_NO_GRAPH=1` or
  `LEWM_NO_FLASH=1` to disable graph replay or specialized attention. `LEWM_PROFILE=1`
  prints a second-step kernel breakdown, excluding optimizer and host work.

### CPU measurements

On an arm64 Mac with Apple Clang 21, batch 2 and the same 224×224 input, we measured
three runs per build. Each timed three updates after one warmup. Medians were
1,641.0 ms/step for the original C release, 1,590.6 for the current single-threaded build,
469.0 with Accelerate and **437.8 with 12 OpenMP threads** (`OMP_WAIT_POLICY=PASSIVE`).
The threaded and serial builds exported identical weights and running statistics after
four updates at 1, 4, 8, 12 and 16 threads. At batch 4 with dropout, OpenMP gave
0.0467% relative gradient L2 error against PyTorch.

## Scaling beyond this model

We also ran the standalone Hopper FP16 executable on three larger shapes.
Each used batch 8, ten actual optimizer steps, two warmup steps excluded
from timing and two validation batches. These runs check execution and finite losses.
The comparisons against PyTorch cover the tiny and two 18M shapes.

| Parameters | ms/step | Windows/s | FP16 activations and scratch, GB | Step 10 loss |
|---:|---:|---:|---:|---:|
| 70,903,790 | 18.49 | 432.67 | 2.76 | 0.321 |
| 295,217,006 | 52.11 | 153.53 | 7.34 | 0.322 |
| 1,090,580,078 | 159.64 | 50.11 | 14.68 | 0.319 |

To try the same model shape on the public data, run

```sh
./train_lewm_hopper --data test.bin --batch 8 --steps 10 --warmup 2 --val 2 --width 1536 --heads 24 --depth 32
```

`--plan` builds the graph and counts storage without allocating model tensors.

```sh
./train_lewm --plan --model lewm --width 8192 --heads 64 --depth 83 --batch 1
```

These are counts from the CPU planner with the same 224×224 input and predictor block count.
The encoder and embedding width change. The predictor's internal attention and MLP widths stay
fixed, so the grid is illustrative. All storage figures are decimal GB.

| Width | Encoder heads | Depth | Parameters | FP32 weights + gradients + Adam | C activations and scratch, batch 1 |
|---:|---:|---:|---:|---:|---:|
| 192 | 3 | 12 | 18,034,478 | 0.289 | 0.216 |
| 384 | 6 | 24 | 70,903,790 | 1.134 | 0.846 |
| 768 | 12 | 32 | 295,217,006 | 4.723 | 2.245 |
| 1,536 | 24 | 32 | 1,090,580,078 | 17.449 | 4.487 |
| 4,096 | 32 | 32 | 7,354,134,638 | 117.666 | 10.845 |
| 8,192 | 64 | 83 | 70,011,379,822 | 1,120.182 | 56.059 |

The trainer runs on a single device. At 70B, the 16 bytes per parameter are already 1.12 TB.
The FP16 executable adds a 2-byte compute copy per weight, another 140 GB. Activation storage,
metadata, library workspaces, data and communication buffers are extra. The 7B and 70B rows are memory estimates only.

A larger implementation would need sharded weights, gradients and optimizer state, activation
recomputation, tensor or pipeline parallelism, distributed checkpointing, and a larger, more
diverse training corpus. To preserve this objective across ranks, share SIGReg directions and
aggregate the real and imaginary sums **before** squaring the discrepancy for each time index.
Use global BatchNorm statistics as well. Gradient accumulation alone changes both statistics.
For a training speedrun, fix the held-out Push-T goals, planner budget and success criterion
before scoring elapsed time to target. Compare several seeds and record data and compile costs.
