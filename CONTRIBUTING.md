# Contributing to lewm.c

Keep the training loop easy to read and the performance claims easy to reproduce.
Bug fixes, faster kernels, tests and clearer explanations are all welcome.

## Get started

Run commands from the repository root. Start with `make demo` to train the tiny
model on synthetic frames. A C11 compiler, Make and Python 3 are enough.

For development we use Python 3.12. Set up a virtual environment and install the
Git hook once per clone.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-dev.txt
pre-commit install
make lint
make check
```

The hook checks staged files for large additions, conflict markers, whitespace,
YAML and TOML errors, Python lint and formatting, C11 warnings and Bash syntax.
`make lint` runs the hooks on all tracked files. If a hook edits a file, review
the diff and stage the changes you want to keep.

## Where to make a change

* [src/train_lewm.c](src/train_lewm.c) is the FP32 reference. Keep its default
  build usable with a C compiler and `-lm`.
* [src/train_lewm.cu](src/train_lewm.cu) contains the CUDA trainers. Keep the
  standalone build independent of cuBLAS and preserve a path for shapes that
  don't fit a specialized kernel.
* [scripts/](scripts/) contains the data packer, reference checks and timing tools.
  Add regression cases to [tests/test_native.py](tests/test_native.py).

Keep each trainer in one source file. When changing the model, update both
implementations and the reference checks. Call out any changes to parameter
order, checkpoint compatibility, data layout or numerical precision in the PR.

## Test your change

`make check` generates small HDF5 episodes locally. To exercise the threaded
path, run `make train_lewm_omp` first. The extra test compares checkpoints from
one and four threads. See the [build notes](docs/DETAILS.md#builds) for Apple Clang.

For numerical changes, follow the [README](README.md#checking-correctness) to
install the verification dependencies and create `test.bin`. Run `make verify`
for the C trainer. For CUDA, set `ARCH` to match your GPU. On an H100, use

```bash
make -j3 ARCH=sm_90 cuda train_lewm_hopper
python3 scripts/verify.py ./train_lewm_native test.bin --model lewm --batch 4 --dropout 0.1
bash scripts/benchmark.sh test.bin
```

Rebuild after changing compiler flags or GPU architecture. For example,
`make -B ARCH=sm_90 train_lewm_native_fp16` forces a fresh build.
Check FP32 first when investigating differences. Include the failing shape and
error measurements when reporting a numerical regression.

## Submit a pull request

Keep each PR focused. Describe the problem, your change and the checks you ran.
Mention any checks you couldn't run. Leave datasets, checkpoints, binaries and
machine-specific paths out of the diff.

For speedups, compare the base and proposed revisions on the same hardware with
identical inputs, initial weights, batch size, precision and schedule. Include
the compiler and flags, hardware, warmup and timed step counts, individual timings
and median frames/s. Report the gradient check alongside the speedup. The
[paired benchmark](docs/DETAILS.md#repeating-the-paired-gpu-comparison) shows the
procedure. Use `src/train_lewm.cu` for revisions after the directory move.

## CI and releases

[GitHub Actions](.github/workflows/ci.yml) runs on pull requests, pushes to
`main`, version tags and manual dispatch. Linux runs the hooks, OpenMP checks
and sanitizers. macOS exercises Accelerate. Both run the CPU demo and tests.
The CUDA job builds all six variants and checks `--plan` without a GPU. Changes
to kernels still need a run on the target hardware.

Maintainers can publish a release by pushing a tag of the form `vMAJOR.MINOR.PATCH`
on the reviewed commit. Once the checks pass, the workflow publishes a GitHub
Release with Linux and macOS CPU archives, a Linux standalone CUDA archive and
`SHA256SUMS`. Each archive includes the data packer. Branch pushes, PRs and
manual runs only run checks.
