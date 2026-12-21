CC ?= cc
PYTHON ?= python3
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -ffp-contract=fast
NVCC ?= nvcc
ARCH ?= native
NVFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo
CUDA_LIBS ?= -lcublas
OMPFLAGS ?= -fopenmp
BLAS ?= $(if $(filter Darwin,$(shell uname -s)),-framework Accelerate,-lopenblas)
CPU_TILE ?= auto
CPU_TUNE_MODEL ?= lewm
CPU_TUNE_THREADS ?= 4
CPU_RETUNE ?= 0
CPU_BUILD := dist/cpu
CPU_INPUTS := src/train_lewm.c src/cpu_gemm.inc scripts/cpu_kernels.py scripts/probe_cpu.c
CPU_TUNE := $(PYTHON) scripts/cpu_kernels.py gemm --cc="$(CC)" --tile=$(CPU_TILE) \
	--model=$(CPU_TUNE_MODEL) --lock=$(CPU_BUILD)/tune.lock $(if $(filter 1,$(CPU_RETUNE)),--retune)

.PHONY: all demo cuda check verify lint check_cpu_opt cpu_force
all: train_lewm

train_lewm: src/train_lewm.c src/cpu_gemm.inc
	$(CC) $(CFLAGS) $< -lm -o $@

demo.bin:
	$(PYTHON) scripts/pack.py --demo $@

demo: train_lewm demo.bin
	./train_lewm --data demo.bin --model tiny --batch 8 --steps 40 --log 10

train_lewm_blas: src/train_lewm.c
	$(CC) $(CFLAGS) -DUSE_BLAS $< $(BLAS) -lm -o $@

train_lewm_omp: src/train_lewm.c src/cpu_gemm.inc
	$(CC) $(CFLAGS) $< $(OMPFLAGS) -lm -o $@

cpu_force:

$(CPU_BUILD)/lewm_pixels_generated.h: scripts/cpu_kernels.py
	$(PYTHON) $< pixels $@

$(CPU_BUILD)/serial/lewm_gemm_selected.h: $(CPU_INPUTS) cpu_force
	$(CPU_TUNE) --cflags="$(CFLAGS)" $@

$(CPU_BUILD)/omp/lewm_gemm_selected.h: $(CPU_INPUTS) cpu_force
	$(CPU_TUNE) --cflags="$(CFLAGS) $(OMPFLAGS)" --ldflags="$(OMPFLAGS)" --threads=$(CPU_TUNE_THREADS) $@

train_lewm_opt: src/train_lewm.c src/cpu_gemm.inc $(CPU_BUILD)/lewm_pixels_generated.h $(CPU_BUILD)/serial/lewm_gemm_selected.h
	$(CC) $(CFLAGS) -DLEWM_CPU_OPT -I$(CPU_BUILD) -I$(CPU_BUILD)/serial $< -lm -o $@

train_lewm_opt_omp: src/train_lewm.c src/cpu_gemm.inc $(CPU_BUILD)/lewm_pixels_generated.h $(CPU_BUILD)/omp/lewm_gemm_selected.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -DLEWM_CPU_OPT -I$(CPU_BUILD) -I$(CPU_BUILD)/omp $< -lm -o $@

train_lewm_blas_opt: src/train_lewm.c $(CPU_BUILD)/lewm_pixels_generated.h
	$(CC) $(CFLAGS) -DUSE_BLAS -DLEWM_CPU_OPT -I$(CPU_BUILD) $< $(BLAS) -lm -o $@

$(CPU_BUILD)/probe: scripts/probe_cpu.c $(CPU_INPUTS) $(CPU_BUILD)/lewm_pixels_generated.h $(CPU_BUILD)/serial/lewm_gemm_selected.h
	$(CC) $(CFLAGS) -DLEWM_CPU_OPT -I$(CPU_BUILD) -I$(CPU_BUILD)/serial $< -lm -o $@

check_cpu_opt: train_lewm_opt $(CPU_BUILD)/probe demo.bin
	$(CPU_BUILD)/probe --check
	./train_lewm_opt --data demo.bin --model tiny --batch 3 --steps 2 --val 1

cuda: train_lewm_native train_lewm_native_fp16 train_lewm_cuda train_lewm_fp16 train_lewm_tf32

train_lewm_native_fp16: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) -DFP16 $< -o $@

train_lewm_hopper: src/train_lewm.cu
	$(NVCC) $(filter-out -arch=%,$(NVFLAGS)) -gencode arch=compute_90a,code=sm_90a -DFP16 -DHOPPER $< -o $@

train_lewm_native: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) $< -o $@

train_lewm_cuda: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

train_lewm_fp16: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) -DFP16 -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

train_lewm_tf32: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) -DTF32 -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

check: train_lewm
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -m pre_commit run --all-files

DATA ?= test.bin
verify: train_lewm
	$(PYTHON) scripts/verify.py ./train_lewm "$(DATA)" --model lewm --dropout 0.1
