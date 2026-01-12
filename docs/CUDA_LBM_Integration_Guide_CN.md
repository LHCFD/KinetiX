# KinetiX 与 CUDA LBM 求解器集成指南

本指南详细说明如何将 KinetiX 化学动力学代码生成器与基于 CUDA 的 LBM（格子玻尔兹曼方法）求解器（如 Samaritan）集成，用于燃烧模拟。

## 目录

1. [概述](#概述)
2. [集成架构](#集成架构)
3. [前置要求](#前置要求)
4. [步骤 1: 生成化学动力学代码](#步骤-1-生成化学动力学代码)
5. [步骤 2: 创建 CUDA 接口层](#步骤-2-创建-cuda-接口层)
6. [步骤 3: 在 LBM 求解器中集成](#步骤-3-在-lbm-求解器中集成)
7. [步骤 4: 数据传输与内存管理](#步骤-4-数据传输与内存管理)
8. [步骤 5: 编译与链接](#步骤-5-编译与链接)
9. [步骤 6: 性能优化](#步骤-6-性能优化)
10. [示例代码](#示例代码)
11. [故障排除](#故障排除)

## 概述

KinetiX 是一个性能可移植的代码生成器，用于化学动力学、热力学和输运性质计算。它可以生成针对 CPU 和 GPU 优化的代码。

本指南将帮助您：
- 从化学反应机理文件生成 CUDA 兼容的化学动力学代码
- 创建 KinetiX 与您的 LBM 求解器之间的接口
- 在 CUDA 内核中调用化学动力学函数
- 优化数据传输和计算性能

## 集成架构

```
┌─────────────────────────────────────────────────────────────┐
│                    LBM 求解器 (Samaritan)                    │
│  ┌────────────────────────────────────────────────────────┐ │
│  │              CUDA 内核 (LBM 计算)                      │ │
│  │  ┌──────────────────────────────────────────────────┐ │ │
│  │  │  流体动力学更新                                   │ │ │
│  │  │          ↓                                        │ │ │
│  │  │  接口层 (kinetix_cuda_interface.cuh)             │ │ │
│  │  │          ↓                                        │ │ │
│  │  │  KinetiX 生成的函数                              │ │ │
│  │  │  - 反应速率计算                                   │ │ │
│  │  │  - 热力学性质                                     │ │ │
│  │  │  - 输运性质                                       │ │ │
│  │  └──────────────────────────────────────────────────┘ │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## 前置要求

### 软件要求
- **Python 3.8+**: 用于运行 KinetiX 代码生成器
- **CUDA 9.0+**: NVIDIA GPU 计算平台
- **CMake 3.21+**: 构建系统
- **C++17 兼容编译器**: nvcc 或 g++/clang++
- **Cantera 2.5+** (可选): 用于验证化学动力学结果

### 硬件要求
- NVIDIA GPU（计算能力 3.5 或更高）
- 足够的 GPU 内存（取决于网格大小和化学机理复杂度）

## 步骤 1: 生成化学动力学代码

### 1.1 安装 KinetiX

```bash
cd /path/to/KinetiX
pip install -e .
```

### 1.2 准备化学反应机理文件

选择或准备您的化学反应机理 YAML 文件。KinetiX 支持 Cantera YAML 格式。

示例机理位置：
- `kinetix/mechanisms/gri30.yaml` - GRI-Mech 3.0（天然气燃烧）
- `kinetix/mechanisms/h2o2.yaml` - 氢气-氧气机理
- 或使用您自己的机理文件

### 1.3 生成 CUDA 优化代码

```bash
# 生成针对 CUDA 优化的代码
python3 -m kinetix \
    --mechanism kinetix/mechanisms/gri30.yaml \
    --output ./cuda_kinetics \
    --unroll-loops \
    --target CUDA \
    --single-precision \
    --align-width 64
```

**参数说明：**
- `--mechanism`: 化学反应机理文件路径
- `--output`: 生成代码的输出目录
- `--unroll-loops`: 展开循环以提高 GPU 性能
- `--target CUDA`: 针对 CUDA 平台优化
- `--single-precision`: 使用单精度（可选，用于提高性能）
- `--align-width 64`: 内存对齐宽度

生成的文件：
```
cuda_kinetics/
├── mech.h                    # 机理信息头文件
├── rates.cpp (或 frates.cpp)  # 反应速率计算
├── enthalpy_RT.cpp           # 焓值计算
├── heat_capacity_R.cpp       # 热容计算
├── conductivity.cpp          # 热导率计算
├── viscosity.cpp             # 粘度计算
└── diffusivity.cpp           # 扩散系数计算
```

## 步骤 2: 创建 CUDA 接口层

### 2.1 创建主接口头文件

参考 `examples/cuda_lbm_integration/kinetix_cuda_interface.cuh`

这个文件提供：
- 设备端函数包装器
- 数据结构定义
- 内存管理辅助函数

### 2.2 转换 KinetiX 函数为 CUDA 设备函数

KinetiX 生成的函数需要添加 `__device__` 或 `__host__ __device__` 修饰符：

```cuda
// 在 KinetiX 生成的 .cpp 文件中添加 CUDA 修饰符
// 或者创建包装器

__device__ void compute_reaction_rates_device(
    const double* state,
    double* reaction_rates,
    int n_species,
    int n_reactions
) {
    // 调用 KinetiX 生成的函数
    // ...
}
```

## 步骤 3: 在 LBM 求解器中集成

### 3.1 在 LBM CUDA 内核中调用化学动力学

```cuda
__global__ void lbm_collision_with_reaction_kernel(
    double* f,              // 分布函数
    double* rho,            // 密度
    double* u,              // 速度
    double* temperature,    // 温度
    double* species,        // 物种质量分数
    int nx, int ny, int nz,
    double dt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (idx < nx && idy < ny && idz < nz) {
        int gid = idx + idy * nx + idz * nx * ny;
        
        // 1. LBM 碰撞步骤
        // ... 您的 LBM 代码 ...
        
        // 2. 提取热化学状态
        double T = temperature[gid];
        double rho_local = rho[gid];
        double Y[NUM_SPECIES];  // NUM_SPECIES 来自 mech.h
        for (int k = 0; k < NUM_SPECIES; k++) {
            Y[k] = species[gid * NUM_SPECIES + k];
        }
        
        // 3. 计算反应速率
        double omega[NUM_SPECIES];
        compute_species_production_rates(T, rho_local, Y, omega);
        
        // 4. 更新物种质量分数
        for (int k = 0; k < NUM_SPECIES; k++) {
            double dY = omega[k] * dt / rho_local;
            Y[k] += dY;
            species[gid * NUM_SPECIES + k] = Y[k];
        }
        
        // 5. 计算新的温度（能量守恒）
        // ... 您的能量方程求解代码 ...
    }
}
```

### 3.2 初始化和内存分配

```cuda
// 在主机代码中
void initialize_chemistry() {
    // 分配设备内存
    cudaMalloc(&d_temperature, nx * ny * nz * sizeof(double));
    cudaMalloc(&d_species, nx * ny * nz * NUM_SPECIES * sizeof(double));
    cudaMalloc(&d_omega, nx * ny * nz * NUM_SPECIES * sizeof(double));
    
    // 初始化化学状态
    // ...
}
```

## 步骤 4: 数据传输与内存管理

### 4.1 优化数据布局

对于 GPU 计算，使用结构数组（AoS）而非数组结构（SoA）：

```cuda
// 推荐：AoS（结构数组）
double species[n_cells * NUM_SPECIES];  // Y0_cell0, Y1_cell0, ..., Y0_cell1, ...

// 不推荐：SoA（数组结构）
double species_Y0[n_cells], species_Y1[n_cells], ...;
```

### 4.2 使用共享内存优化

```cuda
__global__ void optimized_reaction_kernel(...) {
    __shared__ double shared_species[BLOCK_SIZE * NUM_SPECIES];
    
    // 加载到共享内存
    int tid = threadIdx.x;
    if (tid < NUM_SPECIES) {
        shared_species[threadIdx.x * NUM_SPECIES + tid] = 
            species[gid * NUM_SPECIES + tid];
    }
    __syncthreads();
    
    // 使用共享内存计算
    // ...
}
```

### 4.3 异步数据传输

```cuda
// 使用 CUDA 流进行异步操作
cudaStream_t stream1, stream2;
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);

// 重叠数据传输和计算
cudaMemcpyAsync(d_data1, h_data1, size, cudaMemcpyHostToDevice, stream1);
lbm_kernel<<<grid, block, 0, stream1>>>(...);
cudaMemcpyAsync(h_result1, d_result1, size, cudaMemcpyDeviceToHost, stream1);

cudaMemcpyAsync(d_data2, h_data2, size, cudaMemcpyHostToDevice, stream2);
lbm_kernel<<<grid, block, 0, stream2>>>(...);
```

## 步骤 5: 编译与链接

### 5.1 CMakeLists.txt 示例

参考 `examples/cuda_lbm_integration/CMakeLists.txt`

关键配置：
```cmake
cmake_minimum_required(VERSION 3.21)
project(LBM_Kinetics CUDA CXX)

# CUDA 设置
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86)  # 根据您的 GPU 调整

# KinetiX 生成的代码
set(KINETIX_DIR ${CMAKE_SOURCE_DIR}/cuda_kinetics)
include_directories(${KINETIX_DIR})

# 编译 KinetiX 生成的代码为 CUDA
set_source_files_properties(
    ${KINETIX_DIR}/rates.cpp
    ${KINETIX_DIR}/enthalpy_RT.cpp
    ${KINETIX_DIR}/heat_capacity_R.cpp
    PROPERTIES LANGUAGE CUDA
)

# 您的 LBM 求解器源文件
add_executable(lbm_samaritan
    src/main.cu
    src/lbm_kernel.cu
    src/kinetix_interface.cu
    ${KINETIX_DIR}/rates.cpp
    ${KINETIX_DIR}/enthalpy_RT.cpp
    ${KINETIX_DIR}/heat_capacity_R.cpp
)

# 链接 CUDA 库
target_link_libraries(lbm_samaritan
    CUDA::cudart
    CUDA::cuda_driver
)
```

### 5.2 编译命令

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8
```

## 步骤 6: 性能优化

### 6.1 选择合适的线程块大小

```cuda
// 测试不同的线程块配置
dim3 blockSize(16, 16, 1);   // 256 线程/块
dim3 blockSize(32, 8, 1);    // 256 线程/块
dim3 blockSize(8, 8, 8);     // 512 线程/块

dim3 gridSize(
    (nx + blockSize.x - 1) / blockSize.x,
    (ny + blockSize.y - 1) / blockSize.y,
    (nz + blockSize.z - 1) / blockSize.z
);

lbm_collision_with_reaction_kernel<<<gridSize, blockSize>>>(...);
```

### 6.2 使用 nvprof 或 Nsight 进行性能分析

```bash
# 使用 nvprof
nvprof --print-gpu-trace ./lbm_samaritan

# 使用 Nsight Compute
ncu --set full ./lbm_samaritan
```

### 6.3 优化策略

1. **减少寄存器使用**：使用 `__launch_bounds__` 限制每个线程的寄存器数量
2. **合并内存访问**：确保连续线程访问连续内存
3. **减少分支分歧**：尽量避免 if-else 语句导致的 warp 分歧
4. **使用常量内存**：对于机理常数，使用 `__constant__` 内存

```cuda
// 常量内存示例
__constant__ double molecular_weights[NUM_SPECIES];
__constant__ double reaction_coefficients[NUM_REACTIONS * 3];

// 在主机代码中初始化
cudaMemcpyToSymbol(molecular_weights, h_mw, 
                   NUM_SPECIES * sizeof(double));
```

## 示例代码

完整的示例代码位于 `examples/cuda_lbm_integration/` 目录：

```
examples/cuda_lbm_integration/
├── README.md                          # 详细说明
├── CMakeLists.txt                     # 构建配置
├── kinetix_cuda_interface.cuh         # CUDA 接口头文件
├── kinetix_cuda_interface.cu          # CUDA 接口实现
├── lbm_kinetics_kernel.cu             # LBM + 化学反应内核示例
└── main.cu                            # 主程序示例
```

## 故障排除

### 常见问题

#### 1. 编译错误：未定义的引用

**问题**：链接时出现 `undefined reference` 错误

**解决方案**：
- 确保 KinetiX 生成的 .cpp 文件被设置为 CUDA 语言
- 检查 CMakeLists.txt 中的 `set_source_files_properties`

#### 2. 运行时错误：非法内存访问

**问题**：CUDA 错误 `illegal memory access`

**解决方案**：
- 检查数组索引边界
- 使用 `cuda-memcheck` 工具诊断：`cuda-memcheck ./lbm_samaritan`

#### 3. 性能问题：GPU 利用率低

**问题**：GPU 利用率 < 50%

**解决方案**：
- 增加网格大小（处理更多单元）
- 优化内存访问模式
- 减少主机-设备数据传输
- 使用性能分析工具找到瓶颈

#### 4. 数值不稳定

**问题**：化学反应计算出现 NaN 或 Inf

**解决方案**：
- 检查初始条件是否物理合理
- 减小时间步长
- 使用隐式或半隐式时间积分方法
- 添加温度和质量分数的物理边界检查

### 调试技巧

```cuda
// 在内核中打印调试信息
if (idx == 0 && idy == 0 && idz == 0) {
    printf("Temperature: %f\n", T);
    printf("Species[0]: %f\n", Y[0]);
}

// 使用断言
assert(T > 0.0 && T < 10000.0);
assert(rho > 0.0);
```

## 进一步资源

- **KinetiX 文档**: [README.md](../README.md)
- **CUDA 编程指南**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- **Cantera 文档**: https://cantera.org/documentation
- **LBM 方法参考**: 相关学术论文和教科书

## 联系与支持

如果您在集成过程中遇到问题：
1. 查看 KinetiX 的 GitHub Issues
2. 参考 `examples/` 目录中的示例代码
3. 联系 KinetiX 开发团队

## 许可证

本集成指南和示例代码遵循 KinetiX 的 BSD-2 Clause License。
