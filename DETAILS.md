# lewm.c implementation notes

See the [quick start](README.md) to run the trainers. Both programs take the same flags
and read the same files. Python is optional once the data has been packed.

## Builds

Make targets build the same two sources. For example, `make ARCH=sm_90 train_lewm_native_fp16`
builds the CUDA-only half-precision trainer. `make -j3 ARCH=sm_90 cuda` builds every GPU variant.

| Target | Arithmetic | Optional library |
|---|---|---|
| `train_lewm` | C FP32, single thread | None |
| `train_lewm_blas` | C FP32 | Accelerate on macOS, OpenBLAS on Linux |
| `train_lewm_native` | CUDA FP32 | None |
| `train_lewm_native_fp16` | CUDA FP16 tensor cores with FP32 accumulation | None |
| `train_lewm_cuda` | CUDA FP32 | cuBLAS |
| `train_lewm_tf32` | CUDA TF32 GEMMs | cuBLAS |
| `train_lewm_fp16` | CUDA FP16 tensor cores with FP32 accumulation | cuBLAS |

For the last target, add `-DUSE_CUBLAS` and `-lcublas` to the [nvcc command](README.md#quick-start-1-gpu). Only the matrix
multiplications switch to cuBLAS. The attention fast path, loss, optimizer and remaining kernels
stay in the same file. No cuDNN, CUTLASS, Triton, Python or PyTorch runtime is needed to train.

## Push-T format

Both trainers resize source images bilinearly if needed. The public dataset contains
2,336,736 frames at 224×224. Push-T data preparation only needs the packages listed in
[requirements.txt](requirements.txt).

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
evaluation and the 70B shape calculation. The C smoke test also passed AddressSanitizer and
UndefinedBehaviorSanitizer on real data.

The optional reference uses PyTorch and the packages in
[requirements-verify.txt](requirements-verify.txt). It loads identical initial weights into both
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
python3 verify.py ./train_lewm test.bin --published weights.pt --batch 2
```

The converter verifies the checkpoint's SHA-256 digest and combines the separate query, key
and value projections. On two windows C gave validation MSE 0.004380228 versus PyTorch
0.004380221. The largest prediction difference was 0.00000483 and model state was unchanged.
You can also export the converted parameters for direct use in either trainer.

```bash
python3 - <<'PYTHON'
from pathlib import Path
from verify import reference, write_model
write_model(reference("lewm", Path("weights.pt")), Path("published.bin"))
PYTHON
./train_lewm --data test.bin --load published.bin --batch 2 --eval --val 1
```

## Throughput and numerical precision

We ran [benchmark.sh](benchmark.sh) on one H100 80 GB HBM3 with CUDA 13.0 and
PyTorch 2.11.0+cu130. See [measurements](RESULTS.txt). All nine checks passed. Timings
are wall-clock averages over 50 steps after 10 warmup updates. Each step includes input
selection, preprocessing, forward and backward passes, clipping and AdamW.

| Backend | ms/step | Windows/s | Frames/s |
|---|---:|---:|---:|
| CUDA only, FP32 | 596.50 | 214.59 | 858 |
| CUDA with cuBLAS, FP32 | 165.98 | 771.18 | 3,085 |
| CUDA with cuBLAS, TF32 | 88.52 | 1,445.94 | 5,784 |
| Eager PyTorch, BF16 autocast | 66.37 | 1,928.69 | 7,715 |
| Eager PyTorch, FP16 autocast | 66.28 | 1,931.20 | 7,725 |
| **CUDA only, FP16** | **63.56** | **2,013.89** | **8,056** |
| CUDA with cuBLAS, FP16, fused attention disabled | 55.30 | 2,314.58 | 9,258 |
| **CUDA with cuBLAS, FP16** | **38.50** | **3,324.97** | **13,300** |

The benchmark uses `--model lewm`, batch 128 (512 frames), seed 3072 and dropout 0.1.
Initial weights, window order, optimizer settings and schedule match. PyTorch autocast and
native FP16 differ in activation precision. The timed implementations draw their own dropout
masks and projection directions. The three-demo input has two training groups, one validation
group, 369 frames, 239 training windows and 73 validation windows. RGB is GPU resident.
Compilation, packing, initial transfer and validation are excluded. This is one short throughput
measurement. It does not measure storage streaming, `torch.compile`, convergence or planning success.

The CUDA-only path reached 1.04× eager PyTorch FP16 throughput. With cuBLAS, the ratio was 1.72×.
Fused attention reduced FP16 activation and scratch storage from 13.70 GB to 11.25 GB.
FP32 native CUDA had 0.0552% relative gradient L2 error against PyTorch at batch 4 with dropout.
At batch 32 on the same LeWM shape with dropout, CUDA-only FP16 had **13.58%** relative gradient
error and MSE 0.19483 versus FP32 0.19272. On the `clean` variant without dropout, the same
metric was 13.28% (native FP16), 13.22% (cuBLAS FP16) and 4.85% (TF32). A preliminary CUDA/cuBLAS
BF16-activation experiment reached 81.15% error on `clean` and was dropped. Use FP32 to check
numerical changes. The FP16 checks require relative gradient error below 20%, absolute MSE
and SIGReg differences below 0.02 and 0.05, respectively, and a separate optimizer test.

### Longer check on 185 demonstrations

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

* C uses blocked matrix products, contiguous storage and reverse-pass buffer reuse. Only the CLS
  query is needed in the final encoder block. Every patch still contributes keys, values and gradients.
* The standalone CUDA backend uses tiled FP32 matrix multiplication. Its FP16 kernel uses
  asynchronous double-buffered copies to shared memory, tensor-core MMA, register stores
  and split reductions for weight gradients. Master parameters, optimizer state and parameter
  gradients are FP32. FP16 uses fixed loss scaling by 256.
* The FP16 encoder has fused attention forward and backward kernels specialized for 257 tokens
  and 64 channels per head. The backward pass reconstructs probabilities. The small causal
  attention uses a warp per history and head. Bias, residual and activation work is combined
  where possible. CUDA Graphs replay the fixed forward and backward passes.
* RGB stays on the GPU if it fits with headroom. Otherwise the executable gathers a batch from
  the mapped file on the host. `LEWM_STREAM=1` forces that path. Set `LEWM_NO_GRAPH=1` or
  `LEWM_NO_FLASH=1` to disable graph replay or specialized attention. `LEWM_PROFILE=1`
  prints a second-step kernel breakdown, excluding optimizer and host work.

On an arm64 Mac, batch 2 with the original 224×224 images took **1,518.9 ms/step**
in C and **533.5 ms/step** with optional Accelerate. These are short timings over three updates
after one warmup. The C model passed the full gradient check with 0.0467% relative L2 error
at batch 4 with dropout enabled.

## Scaling beyond this model

On the same H100 we ran the CUDA-only FP16 executable on three larger shapes.
Each used batch 8, ten actual optimizer steps, two warmup steps excluded
from timing and two validation batches. These runs check execution and finite losses.
The comparisons against PyTorch cover the tiny and two 18M shapes.

| Parameters | ms/step | Windows/s | FP16 activations and scratch, GB | Step 10 loss |
|---:|---:|---:|---:|---:|
| 70,903,790 | 30.18 | 265.08 | 2.76 | 0.334 |
| 295,217,006 | 102.96 | 77.70 | 7.34 | 0.326 |
| 1,090,580,078 | 336.59 | 23.77 | 14.68 | 0.328 |

To try the same model shape on the public data, run

```sh
./train_lewm_native_fp16 --data pusht.bin --batch 8 --steps 10 --warmup 2 --val 2 --width 1536 --heads 24 --depth 32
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
