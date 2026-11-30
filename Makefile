NVCC ?= $(shell which nvcc 2>/dev/null || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | tail -n 1 || echo nvcc)
NVCC_ARCH ?= -arch=native
CXX  ?= g++
HOST_CXX := $(shell which g++-12 2>/dev/null)
NVCC_HOST_FLAG := $(if $(HOST_CXX),-ccbin $(HOST_CXX),)

all: model_4gram.bin search_preimage

model_4gram.bin: data/blind_titles.txt build_model.py
	python3 build_model.py --corpus data/blind_titles.txt --out model_4gram.bin

search_preimage: search_preimage.cu
	$(NVCC) -O3 $(NVCC_ARCH) $(NVCC_HOST_FLAG) -U_GNU_SOURCE search_preimage.cu -o search_preimage

cpu: model_4gram.bin search_preimage_cpu

search_preimage_cpu: search_preimage.cu
	$(CXX) -O3 -fopenmp -x c++ search_preimage.cu -o search_preimage_cpu

clean:
	rm -f search_preimage search_preimage_cpu model_4gram.bin
