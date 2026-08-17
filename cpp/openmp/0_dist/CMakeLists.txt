# compile direct N-body code (GPU implementation using OpenMP target directives: distribute directives, use of Unified Memory)
project(omp_dist CXX)
message(STATUS "Generate ${PROJECT_NAME} ...")

# define the executable
if(HERMITE_SCHEME)
    set(SOURCES ${PROJECT_SOURCE_DIR}/nbody_hermite4.cpp)
else(HERMITE_SCHEME)
    set(SOURCES ${PROJECT_SOURCE_DIR}/nbody_leapfrog2.cpp)
endif(HERMITE_SCHEME)

add_executable(${PROJECT_NAME}
    ${SOURCES}
)

# apply common settings
include(${USER_MODULE_PATH}/apply_common_settings.cmake)
target_compile_definitions(${PROJECT_NAME} PUBLIC
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<BOOL:${OVERWRITE_DEFAULT}>>:NTHREADS=\(${NTHREADS}U\)>
)

# add GPU configuration
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<AND:$<BOOL:${OpenMP_FOUND}>,$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>>:-mp=gpu>
    $<$<AND:$<BOOL:${OpenMP_FOUND}>,$<NOT:$<BOOL:${GPU_EXECUTION}>>,$<CXX_COMPILER_ID:NVHPC>>:-mp=multicore>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>,$<BOOL:${TIGHTLY_COUPLED_CPU_GPU}>,$<BOOL:${RELAX_RSQRT_ACCURACY}>>:-gpu=cc${GPU_ARCH},mem:unified:nomanagedalloc,fastmath>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>,$<BOOL:${TIGHTLY_COUPLED_CPU_GPU}>,$<NOT:$<BOOL:${RELAX_RSQRT_ACCURACY}>>>:-gpu=cc${GPU_ARCH},mem:unified:nomanagedalloc>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>,$<NOT:$<BOOL:${TIGHTLY_COUPLED_CPU_GPU}>>,$<BOOL:${RELAX_RSQRT_ACCURACY}>>:-gpu=cc${GPU_ARCH},managed,fastmath>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>,$<NOT:$<BOOL:${TIGHTLY_COUPLED_CPU_GPU}>>,$<NOT:$<BOOL:${RELAX_RSQRT_ACCURACY}>>>:-gpu=cc${GPU_ARCH},managed>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>>:-Minfo=accel,opt,mp>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<BOOL:${GPU_AMD}>>:--offload-arch=${GPU_ARCH}>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<BOOL:${GPU_INTEL}>>:-fopenmp-targets=spir64_gen -Xs "-device ${GPU_ARCH}" >
)
target_link_libraries(${PROJECT_NAME} PRIVATE
    $<$<AND:$<BOOL:${OpenMP_FOUND}>,$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>>:-mp=gpu>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>,$<BOOL:${TIGHTLY_COUPLED_CPU_GPU}>>:-gpu=mem:unified:nomanagedalloc>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<CXX_COMPILER_ID:NVHPC>,$<NOT:$<BOOL:${TIGHTLY_COUPLED_CPU_GPU}>>>:-gpu=managed>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<BOOL:${GPU_AMD}>>:--offload-arch=${GPU_ARCH}>
    $<$<AND:$<BOOL:${GPU_EXECUTION}>,$<BOOL:${GPU_INTEL}>>:-fopenmp-targets=spir64_gen -Xs "-device ${GPU_ARCH}" >
    $<$<AND:$<BOOL:${OpenMP_FOUND}>,$<NOT:$<BOOL:${GPU_EXECUTION}>>,$<CXX_COMPILER_ID:NVHPC>>:-mp=multicore>
)
