# lewm.c

[![CI and releases](https://github.com/krammnic/lewm.c/actions/workflows/ci.yml/badge.svg)](https://github.com/krammnic/lewm.c/actions/workflows/ci.yml)

Train a world model from pixels and actions in plain C or CUDA. The first model here is
[LeWorldModel](https://github.com/lucas-maes/le-wm) (18M parameters) on
[Push-T](https://huggingface.co/datasets/quentinll/lewm-pusht). Given a few frames and
the actions between them, the model learns to predict the next frame's representation.

On one H100, the 18M model trains at **14,114 frames/s in standalone CUDA** and
**15,045 frames/s with cuBLAS**. [Benchmarks](#how-fast-is-it) include the optimizer step.

The idea comes from [llm.c](https://github.com/karpathy/llm.c). If you want to understand
the training loop, start with [train_lewm.c](src/train_lewm.c). It's about 900 lines of
FP32 C. For the GPU kernels, go to [train_lewm.cu](src/train_lewm.cu).
Each file has the entire forward pass, backward pass and AdamW update. You can build
either one on its own. Run the commands below from the repository root.

## layout

| Directory | What's inside |
|---|---|
| [src/](src/) | The two standalone trainers |
| [scripts/](scripts/) | Push-T packing, PyTorch verification and benchmarking |
| [tests/](tests/) | CPU regression tests with synthetic data |
| [docs/](docs/) | Implementation notes and benchmark logs |

See [CONTRIBUTING.md](CONTRIBUTING.md) to set up the hooks, test a change or submit a speedup.

## quick start (CPU)

On macOS or Linux, with a C compiler, Make and Python 3, run

```bash
make demo
```

This generates four short videos of a moving square and trains a 72K-parameter model
for 40 steps. No downloads or pip installs. Python generates the input file once.
Here are the equivalent build and training commands once you have `demo.bin`.

```bash
cc -O3 -std=c11 -ffp-contract=fast src/train_lewm.c -lm -o train_lewm
./train_lewm --data demo.bin --model tiny --batch 8 --steps 40 --log 10
```

Here's part of the output on Apple silicon.

```text
step=1 mse=0.244512886 sigreg=2.64469004 loss=0.482534989 grad_norm=1.27150011
step=10 mse=0.256843746 sigreg=2.74284887 loss=0.503700144 grad_norm=1.11955237
step=20 mse=0.224479884 sigreg=2.62947583 loss=0.461132709 grad_norm=1.42154276
step=30 mse=0.215155318 sigreg=2.74462318 loss=0.462171405 grad_norm=0.947056472
step=40 mse=0.208475783 sigreg=2.71768713 loss=0.453067625 grad_norm=1.02529538
```

`mse` measures the prediction error. `sigreg` keeps the encoder from solving the task
by mapping every image to the same vector. The loss is `mse + 0.09 * sigreg`.

## optional CPU kernels

`make train_lewm_opt` generates an AVX2/FMA or Arm NEON FP32 kernel and tunes the
output tile on the build machine. `CPU_TUNE_MODEL=tiny` tunes for the demo
shapes. The tuner tests a small set of tile sizes and the scalar path, caches
the measured winner, and compiles that choice into the executable. Use
`CPU_RETUNE=1` to rerun tuning, or `CPU_TILE=6x16` (or `none`) for a fixed choice
and cross builds. `--plan` reports the selected CPU kernel.

`make train_lewm_blas_opt` combines generated pixel preparation with the usual
BLAS, including Accelerate on Apple Silicon. `make train_lewm_opt_omp` enables
OpenMP and tunes with `CPU_TUNE_THREADS=4` by default. Run `make check_cpu_opt`
for differential checks and a short training run. See the
[CPU benchmark instructions](docs/CPU_BENCHMARK_LLM.md) for a sequential comparison.

## training on Push-T

For real data, download the [expert trajectories](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/main)
and pack them once. You'll need `curl`, `zstd` and about 65 GB of free disk space during conversion.
The data and verification tools were tested with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
curl -fL -C - -o pusht_expert_train.h5.zst \
  https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst
zstd -d pusht_expert_train.h5.zst
python3 scripts/pack.py pusht_expert_train.h5 pusht.bin --replays 1
```

This picks one replay of each of the 185 demonstrations and produces a 3.5 GB file.
Keep `--replays 1` for a first run. Packing every replay takes about 352 GB.
Both trainers read the same file. Here's the full 18M model on CPU.

```bash
make train_lewm
./train_lewm --data pusht.bin --batch 2 --steps 4
```

With an OpenMP compiler, you can run the same C kernels on multiple cores.
See the [build notes](docs/DETAILS.md#builds) for Apple Clang.

```bash
make train_lewm_omp
OMP_NUM_THREADS=12 ./train_lewm_omp --data pusht.bin --batch 2 --steps 4
```

## quick start (1 GPU)

On an H100 with the CUDA toolkit on Linux, run

```bash
make train_lewm_hopper
./train_lewm_hopper --data pusht.bin --batch 128 --steps 300 --warmup 10 --log 50 --val 20
```

This builds just `train_lewm.cu`. The encoder uses handwritten warp-group matrix
multiplies and asynchronous tile loads. For a portable FP16 build on Ampere or newer,
change `sm_80` to your GPU architecture.

```bash
nvcc -O3 -std=c++17 -arch=sm_80 -DFP16 src/train_lewm.cu -o train_lewm_native_fp16
./train_lewm_native_fp16 --data pusht.bin --batch 128 --steps 300 --warmup 10 --log 50 --val 20
```

For the fastest result we've measured on an H100, build the same file with cuBLAS.

```bash
make ARCH=sm_90 train_lewm_fp16
./train_lewm_fp16 --data pusht.bin --batch 128 --steps 300 --warmup 10 --log 50 --val 20
```

Use `--plan` to estimate memory before allocating the model. For FP32, build
`train_lewm_native` or omit `-DFP16` from the nvcc command.

## how fast is it?

One H100 80 GB, 128 windows per step, four 224×224 frames per window. Each run
times 50 training steps after 10 warmup steps. CUDA numbers are medians of three runs.
The eager PyTorch number is a single run on the same GPU.

| Implementation | ms/step | Frames/s |
|---|---:|---:|
| PyTorch eager, FP16 autocast | 66.82 | 7,663 |
| CUDA only, FP16, portable | 51.23 | 9,995 |
| CUDA only, FP16, Hopper | **36.28** | **14,114** |
| CUDA + cuBLAS, FP16 | **34.03** | **15,045** |

We also timed the [initial release](https://github.com/krammnic/lewm.c/commit/0847058)
on the same GPU. Standalone CUDA went from 8,142 to 9,995 frames/s with the portable
kernels (+23%) and to 14,114 with the Hopper kernels (+73%). The cuBLAS build went
from 13,290 to 15,045 (+13%).

The benchmark uses three Push-T demonstrations in GPU memory. Each run starts with
the same weights and sees the same windows. Precision policies and random masks differ.
The numbers measure training throughput. We haven't measured time to a target Push-T
success rate yet.

The largest run so far was a ten-step check at **1.09B parameters** on one H100.
See the [implementation notes](docs/DETAILS.md) for larger configurations, memory use,
checkpointing and the [full measurements](docs/RESULTS.txt).

## checking correctness

`make check` runs the CPU tests with the dependencies in `requirements.txt`.
For an independent check, [verify.py](scripts/verify.py) uses [CleanJepa](https://github.com/HappyFox001/CleanJepa)
as a PyTorch reference. With the HDF5 file from above, run

```bash
python3 -m pip install -r requirements-verify.txt
python3 scripts/pack.py pusht_expert_train.h5 test.bin --demos 3 --replays 1
make verify
```

This compares a training step, including every parameter gradient. On the 18M model
the relative gradient error was 0.047% in C and 0.055% in CUDA at batch 4 in FP32.
The Hopper FP16 check at batch 32 gave 12.7%. Use FP32 when checking a new kernel.

Run `bash scripts/benchmark.sh test.bin` on an H100 with cuBLAS for the full check and a timing run.
See [paired runs](docs/DETAILS.md#repeating-the-paired-gpu-comparison) to reproduce the three-run medians.
