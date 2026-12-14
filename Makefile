# multitap build. `make` builds the library with the CUDA backend when nvcc is
# present; `make CUDA=0` builds the CPU-only library.
NVCC ?= $(firstword $(wildcard /usr/local/cuda/bin/nvcc) $(shell command -v nvcc 2>/dev/null))
CUDA ?= $(if $(NVCC),1,0)
CXX ?= g++
CXXFLAGS = -O3 -std=c++17 -fPIC -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -march=native
BUILD = build
OBJ = $(BUILD)/obj-cuda$(CUDA)
HEADERS = $(wildcard src/*.h) $(wildcard src/*.inc)

OBJS = $(OBJ)/engine.o $(OBJ)/cart.o
LIBS = -fopenmp
ifeq ($(CUDA),1)
CXXFLAGS += -DMT_CUDA
OBJS += $(OBJ)/gpu.o
CUDA_HOME = $(patsubst %/bin/nvcc,%,$(NVCC))
LIBS += -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64
endif

all: $(BUILD)/libmultitap.so $(BUILD)/mt

$(OBJ)/%.o: src/%.cpp $(HEADERS)
	@mkdir -p $(OBJ)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ)/gpu.o: src/gpu.cu $(HEADERS)
	@mkdir -p $(OBJ)
	$(NVCC) -O3 -std=c++17 -Xcompiler -fPIC -DMT_CUDA -c $< -o $@

$(BUILD)/libmultitap.so: $(OBJS)
	$(CXX) -shared -o $@ $(OBJS) $(LIBS)

$(BUILD)/mt: src/cli.cpp $(BUILD)/libmultitap.so src/multitap.h
	$(CXX) $(CXXFLAGS) src/cli.cpp -o $@ -L$(BUILD) -lmultitap -Wl,-rpath,'$$ORIGIN' $(LIBS)

clean:
	rm -rf $(BUILD)

.PHONY: all clean
