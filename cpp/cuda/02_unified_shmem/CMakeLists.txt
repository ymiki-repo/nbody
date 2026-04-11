# compile direct N-body code (GPU implementation in CUDA C++: use of Unified Memory, rsqrtf(), and shared memory)
project(cuda_unified_shmem CXX CUDA)
message(STATUS "Generate ${PROJECT_NAME} ...")

# define the executable
if(HERMITE_SCHEME)
    set(SOURCES ${PROJECT_SOURCE_DIR}/nbody_hermite4.cu)
else(HERMITE_SCHEME)
    set(SOURCES ${PROJECT_SOURCE_DIR}/nbody_leapfrog2.cu)
endif(HERMITE_SCHEME)

add_executable(${PROJECT_NAME}
    ${SOURCES}
)

find_package(CUDA REQUIRED)

# apply common settings
include(${USER_MODULE_PATH}/apply_common_settings.cmake)
target_compile_definitions(${PROJECT_NAME} PUBLIC
    $<$<BOOL:${OVERWRITE_DEFAULT}>:NTHREADS=\(${NTHREADS}U\)>
    $<$<BOOL:${OVERWRITE_DEFAULT}>:NUNROLL=\(${NUNROLL}\)>
)

# add GPU configuration for NVIDIA GPU
# target_compile_options(${PROJECT_NAME} PRIVATE
# --compiler-bindir=${CMAKE_CXX_COMPILER}
# )
if(${GPU_ARCH} EQUAL ${GPU_MODE})
    set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_ARCHITECTURES ${GPU_ARCH})
else(${GPU_ARCH} EQUAL ${GPU_MODE})
    target_compile_options(${PROJECT_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-gencode arch=compute_${GPU_MODE},code=sm_${GPU_ARCH}>
    )
endif(${GPU_ARCH} EQUAL ${GPU_MODE})
