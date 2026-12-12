# Makefile for Application 3: Embedded Cluster Assembly & Gas Expulsion (`librumi.a` host coupling)
# Links plain C++20 host code (`gas_expulsion_driver.cpp`) with the host's `mpicxx` directly
# against `<RUMI_LIB_DIR>/rumi-lib.mk` (no Kokkos headers or nvcc_wrapper required!).

RUMI_LIB_DIR ?= /ptmp/uli/rumi-paper-out/librumi-cuda
include $(RUMI_LIB_DIR)/rumi-lib.mk

MPICXX ?= mpicxx
CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra

ifeq ($(RUMI_LIB_MPI),ON)
  CXXFLAGS += -DUSE_MPI
endif

HDF5_LIBS :=
ifeq ($(RUMI_LIB_HDF5),TRUE)
  HDF5_LIBDIR := $(shell pkg-config --variable=libdir hdf5 2>/dev/null || echo "$(HDF5_HOME)/lib")
  HDF5_LIBS := -L$(HDF5_LIBDIR) -Wl,-rpath,$(HDF5_LIBDIR) -lhdf5
endif

all: gas_expulsion_driver

gas_expulsion_driver: gas_expulsion_driver.cpp
	$(MPICXX) $(CXXFLAGS) $(RUMI_LIB_INCL) $< -o $@ $(RUMI_LIB_LIBS) $(HDF5_LIBS)

clean:
	rm -f gas_expulsion_driver
