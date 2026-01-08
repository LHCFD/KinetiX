cmake_minimum_required(VERSION 3.21)
project(LBM_Kinetics_Example LANGUAGES CUDA CXX)

# ============================================================================
# CUDA Configuration
# ============================================================================

# Enable CUDA language
enable_language(CUDA)

# Set C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Set CUDA architectures (adjust based on your GPU)
# Common values:
#   70 - Volta (V100)
#   75 - Turing (RTX 2080)
#   80 - Ampere (A100)
#   86 - Ampere (RTX 3090)
#   89 - Ada Lovelace (RTX 4090)
set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86)

# CUDA compilation flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -use_fast_math")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3")
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G -g")

# ============================================================================
# KinetiX Generated Code Configuration
# ============================================================================

# Path to KinetiX generated code
# You should generate this first using:
# python3 -m kinetix --mechanism <mech.yaml> --output ./generated_kinetics --unroll-loops --target CUDA
set(KINETIX_GENERATED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/generated_kinetics")

# Check if generated code exists, if not provide warning
if(NOT EXISTS "${KINETIX_GENERATED_DIR}/mech.h")
    message(WARNING 
        "KinetiX generated code not found in ${KINETIX_GENERATED_DIR}\n"
        "Please generate the code first using:\n"
        "  python3 -m kinetix --mechanism kinetix/mechanisms/gri30.yaml \\\n"
        "                     --output ${KINETIX_GENERATED_DIR} \\\n"
        "                     --unroll-loops --target CUDA --single-precision"
    )
endif()

# Include directory for generated code
include_directories(${KINETIX_GENERATED_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# ============================================================================
# Source Files
# ============================================================================

# Main example sources
set(EXAMPLE_SOURCES
    main.cu
    kinetix_cuda_interface.cu
    lbm_kinetics_kernel.cu
)

# KinetiX generated sources (if they exist)
# These will be compiled as CUDA code
set(KINETIX_SOURCES "")
if(EXISTS "${KINETIX_GENERATED_DIR}/mech.h")
    # Optionally include generated .cpp files
    # Note: You may need to modify these files to add __device__ qualifiers
    # or compile them separately
    
    # Example: if you have wrapped versions
    # set(KINETIX_SOURCES
    #     ${KINETIX_GENERATED_DIR}/rates.cpp
    #     ${KINETIX_GENERATED_DIR}/enthalpy_RT.cpp
    #     ${KINETIX_GENERATED_DIR}/heat_capacity_R.cpp
    # )
    
    # Set these as CUDA sources
    # set_source_files_properties(
    #     ${KINETIX_SOURCES}
    #     PROPERTIES LANGUAGE CUDA
    # )
endif()

# ============================================================================
# Executable Target
# ============================================================================

add_executable(lbm_kinetics_example
    ${EXAMPLE_SOURCES}
    ${KINETIX_SOURCES}
)

# ============================================================================
# Compile Options
# ============================================================================

# C++ compile options
target_compile_options(lbm_kinetics_example PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
)

# CUDA compile options
target_compile_options(lbm_kinetics_example PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        --expt-extended-lambda
    >
)

# ============================================================================
# Definitions
# ============================================================================

# Uncomment to use single precision
# target_compile_definitions(lbm_kinetics_example PRIVATE USE_SINGLE_PRECISION)

# ============================================================================
# Link Libraries
# ============================================================================

# Link CUDA runtime
target_link_libraries(lbm_kinetics_example
    CUDA::cudart
    CUDA::cuda_driver
)

# Math library
target_link_libraries(lbm_kinetics_example m)

# ============================================================================
# Installation
# ============================================================================

install(TARGETS lbm_kinetics_example
    RUNTIME DESTINATION bin
)

# ============================================================================
# Print Configuration
# ============================================================================

message(STATUS "")
message(STATUS "========================================")
message(STATUS "LBM Kinetics Example Configuration")
message(STATUS "========================================")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "CUDA Version: ${CMAKE_CUDA_COMPILER_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "KinetiX Dir: ${KINETIX_GENERATED_DIR}")
message(STATUS "========================================")
message(STATUS "")

# ============================================================================
# Build Instructions Help
# ============================================================================

if(NOT EXISTS "${KINETIX_GENERATED_DIR}/mech.h")
    message(STATUS "")
    message(STATUS "========================================")
    message(STATUS "  IMPORTANT: Generate KinetiX Code First")
    message(STATUS "========================================")
    message(STATUS "")
    message(STATUS "1. Generate chemical kinetics code:")
    message(STATUS "   cd ${CMAKE_SOURCE_DIR}/../..")
    message(STATUS "   python3 -m kinetix \\")
    message(STATUS "       --mechanism kinetix/mechanisms/gri30.yaml \\")
    message(STATUS "       --output ${KINETIX_GENERATED_DIR} \\")
    message(STATUS "       --unroll-loops \\")
    message(STATUS "       --target CUDA \\")
    message(STATUS "       --single-precision")
    message(STATUS "")
    message(STATUS "2. Then build this example:")
    message(STATUS "   mkdir -p build && cd build")
    message(STATUS "   cmake ..")
    message(STATUS "   make")
    message(STATUS "")
    message(STATUS "3. Run the example:")
    message(STATUS "   ./lbm_kinetics_example")
    message(STATUS "")
    message(STATUS "========================================")
    message(STATUS "")
endif()
