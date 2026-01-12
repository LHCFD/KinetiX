# CUDA LBM Integration Example

This directory contains example code demonstrating how to integrate KinetiX-generated chemical kinetics routines with a CUDA-based Lattice Boltzmann Method (LBM) solver for combustion simulations.

## Files

- `kinetix_cuda_interface.cuh` - Main CUDA interface header file
- `kinetix_cuda_interface.cu` - CUDA interface implementation
- `lbm_kinetics_kernel.cu` - Example LBM kernel with chemical reactions
- `main.cu` - Example main program
- `CMakeLists.txt` - Build configuration

## Quick Start

### 1. Generate KinetiX Code

First, generate the chemical kinetics code using KinetiX:

```bash
cd /path/to/KinetiX
python3 -m kinetix \
    --mechanism kinetix/mechanisms/gri30.yaml \
    --output examples/cuda_lbm_integration/generated_kinetics \
    --unroll-loops \
    --target CUDA \
    --single-precision
```

### 2. Build the Example

```bash
cd examples/cuda_lbm_integration
mkdir build && cd build
cmake ..
make
```

### 3. Run the Example

```bash
./lbm_kinetics_example
```

## Integration Overview

The integration follows these steps:

1. **Code Generation**: KinetiX generates optimized chemical kinetics code
2. **CUDA Wrapping**: Interface layer wraps generated functions for CUDA device execution
3. **LBM Integration**: LBM kernels call chemistry functions during collision step
4. **Memory Management**: Efficient data layout and transfer between host and device

## Customization

To adapt this example for your LBM solver (e.g., Samaritan):

1. Replace the example LBM kernel with your actual LBM implementation
2. Adjust the data structures to match your solver's format
3. Modify the chemistry integration points based on your operator splitting scheme
4. Optimize thread block sizes for your specific GPU architecture

## Performance Notes

- Use `--unroll-loops` for better GPU performance
- Consider `--single-precision` if double precision is not required
- Optimize memory access patterns (coalesced access)
- Use shared memory for frequently accessed data
- Profile with `nvprof` or Nsight Compute

## See Also

- [CUDA LBM Integration Guide (Chinese)](../../docs/CUDA_LBM_Integration_Guide_CN.md)
- [KinetiX README](../../README.md)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
