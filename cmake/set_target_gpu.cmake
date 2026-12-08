set(GPU_VENDOR NVIDIA CACHE STRING "target GPU vendor: NVIDIA, AMD, INTEL, or NONE (default: NVIDIA)")
set_property(CACHE GPU_VENDOR PROPERTY STRINGS NVIDIA AMD INTEL NONE)
message(STATUS "GPU_VENDOR = ${GPU_VENDOR}")

set(USE_GPU OFF)
set(GPU_NVIDIA OFF)
set(GPU_AMD OFF)
set(GPU_INTEL OFF)

if(NOT "${GPU_VENDOR}" STREQUAL "NONE")
    set(USE_GPU ON)

    # configuration for NVIDIA GPUs
    if("${GPU_VENDOR}" STREQUAL "NVIDIA")
        # global settings for NVIDIA GPUs
        set(GPU_NVIDIA ON)
        option(USE_CUDA "On to use CUDA C++ backend" OFF)
        option(USE_OpenACC "On to use OpenACC backend" ON)
        option(USE_OpenMP_target "On to use OpenMP target backend" ON)
        option(TIGHTLY_COUPLED_CPU_GPU "ON for NVIDIA CPU and GPU fused via NVLink-C2C such as GH200 (-gpu=mem:unified), OFF for GPUs on PCIe (-gpu=mem:managed)" ON)

        # set GPU architecture for NVIDIA GPUs
        # -gencode arch=compute_XX,code=sm_YY
        # arch=compute_XX
        set(GPU_ARCH 90 CACHE STRING "target GPU architecture: 100 (Blackwell), 90 (Hopper), 80 (Ampere), 70 (Volta)")
        set_property(CACHE GPU_ARCH PROPERTY STRINGS 100 90 80 70)

        # code=sm_YY
        set(GPU_MODE ${GPU_ARCH} CACHE STRING "target GPU mode: 100 (Blackwell), 90 (Hopper), 80 (Ampere), 70 (Volta)")
        set_property(CACHE GPU_MODE PROPERTY STRINGS 100 90 80 70)

        if(${GPU_MODE} GREATER ${GPU_ARCH})
            set(GPU_MODE ${GPU_ARCH})
        endif(${GPU_MODE} GREATER ${GPU_ARCH})

        message(STATUS "GPU_ARCH = ${GPU_ARCH}")
        message(STATUS "GPU_MODE = ${GPU_MODE}")
    endif("${GPU_VENDOR}" STREQUAL "NVIDIA")

    # configuration for AMD GPUs
    if("${GPU_VENDOR}" STREQUAL "AMD")
        # global settings for AMD GPUs
        set(USE_GPU ON)
        set(GPU_AMD ON)
        set(USE_CUDA OFF)
        option(USE_HIP "On to use HIP C++ backend" OFF)
        option(USE_OpenMP_target "On to use OpenMP target backend" ON)

        # set GPU architecture for AMD GPUs
        set(GPU_ARCH gfx942 CACHE STRING "target GPU architecture: gfx942 (CDNA 3 (MI300A)), gfx90a (CDNA 2), gfx908 (CDNA 1)")
        set_property(CACHE GPU_ARCH PROPERTY STRINGS gfx942 gfx90a gfx908)
        message(STATUS "GPU_ARCH = ${GPU_ARCH}")
    endif("${GPU_VENDOR}" STREQUAL "AMD")

    # configuration for Intel GPUs
    if("${GPU_VENDOR}" STREQUAL "INTEL")
        # global settings for Intel GPUs
        set(USE_GPU ON)
        set(GPU_INTEL ON)
        set(USE_CUDA OFF)
        set(USE_HIP OFF)
        option(USE_OpenMP_target "On to use OpenMP target backend" ON)

        # set GPU architecture for Intel GPUs
        set(GPU_ARCH pvc CACHE STRING "target GPU architecture: pvc (Ponte Vecchio)")
        set_property(CACHE GPU_ARCH PROPERTY STRINGS pvc)
        message(STATUS "GPU_ARCH = ${GPU_ARCH}")
    endif("${GPU_VENDOR}" STREQUAL "INTEL")

    message(STATUS "USE_CUDA is ${USE_CUDA}")
    message(STATUS "USE_HIP is ${USE_HIP}")
    message(STATUS "USE_OpenACC is ${USE_OpenACC}")
    message(STATUS "USE_OpenMP_target is ${USE_OpenMP_target}")
    message(STATUS "TIGHTLY_COUPLED_CPU_GPU is ${TIGHTLY_COUPLED_CPU_GPU}")
endif(NOT "${GPU_VENDOR}" STREQUAL "NONE")
