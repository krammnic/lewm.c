CC ?= cc
PYTHON ?= python3
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -ffp-contract=fast
NVCC ?= nvcc
ARCH ?= native
NVFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo
CUDA_LIBS ?= -lcublas
BLAS ?= $(if $(filter Darwin,$(shell uname -s)),-framework Accelerate,-lopenblas)

.PHONY: all demo cuda check verify
all: train_lewm

train_lewm: train_lewm.c
	$(CC) $(CFLAGS) $< -lm -o $@

demo.bin:
	$(PYTHON) pack.py --demo $@

demo: train_lewm demo.bin
	./train_lewm --data demo.bin --model tiny --batch 8 --steps 40 --log 10

train_lewm_blas: train_lewm.c
	$(CC) $(CFLAGS) -DUSE_BLAS $< $(BLAS) -lm -o $@

cuda: train_lewm_native train_lewm_native_fp16 train_lewm_cuda train_lewm_fp16 train_lewm_tf32

train_lewm_native_fp16: train_lewm.cu
	$(NVCC) $(NVFLAGS) -DFP16 $< -o $@

train_lewm_native: train_lewm.cu
	$(NVCC) $(NVFLAGS) $< -o $@

train_lewm_cuda: train_lewm.cu
	$(NVCC) $(NVFLAGS) -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

train_lewm_fp16: train_lewm.cu
	$(NVCC) $(NVFLAGS) -DFP16 -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

train_lewm_tf32: train_lewm.cu
	$(NVCC) $(NVFLAGS) -DTF32 -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

check: train_lewm
	$(PYTHON) -m unittest -v test_native

DATA ?= test.bin
verify: train_lewm
	$(PYTHON) verify.py ./train_lewm "$(DATA)" --model lewm --dropout 0.1
