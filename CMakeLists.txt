cmake_minimum_required(VERSION 3.18)
project(ascend_gc_moe LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# RUN_MODE:
#   sim -> HOST_NATIVE_SIM (Zero-dependency C++20 multi-threaded DaVinci simulator)
#   cpu -> ASCENDC_CPU_DEBUG (Official CANN 8.5.2 tikicpulib CPU twin-debug)
#   npu -> ASCEND_NPU (Ascend 910C NPU on-board compilation via bisheng + cann-shmem)
set(RUN_MODE "sim" CACHE STRING "Build mode: sim | cpu | npu")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime
)

if(RUN_MODE STREQUAL "sim")
    message(STATUS ">>> Building ascend_gc_moe in HOST_NATIVE_SIM mode <<<")
    add_compile_definitions(HOST_NATIVE_SIM)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -Wall -Wextra -pthread")

    add_executable(probe_green_context
        tests/probe_green_context.cpp
        csrc/kernels/probe_kernels.cpp
    )
    add_executable(test_cpu_twin_debug
        tests/test_cpu_twin_debug.cpp
        csrc/kernels/weight_prepack.cpp
        csrc/runtime/green_ctx_pair.cpp
        csrc/runtime/shmem_workspace.cpp
    )

elseif(RUN_MODE STREQUAL "cpu")
    message(STATUS ">>> Building ascend_gc_moe in CANN 8.5.2 ASCENDC_CPU_DEBUG mode <<<")
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    else()
        set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
    endif()

    add_compile_definitions(ASCENDC_CPU_DEBUG)
    include_directories(
        ${ASCEND_HOME_PATH}/include
        ${ASCEND_HOME_PATH}/tools/tikicpulib/include
    )
    link_directories(
        ${ASCEND_HOME_PATH}/tools/tikicpulib/lib
        ${ASCEND_HOME_PATH}/lib64
    )

    add_executable(probe_green_context_cpu
        tests/probe_green_context.cpp
        csrc/kernels/probe_kernels.cpp
    )
    target_link_libraries(probe_green_context_cpu PRIVATE tikicpulib pthread)

    add_executable(test_cpu_twin_debug_cann
        tests/test_cpu_twin_debug.cpp
        csrc/kernels/weight_prepack.cpp
        csrc/kernels/role1_dispatch.cpp
        csrc/kernels/role2_compute.cpp
        csrc/kernels/role12_spatial.cpp
        csrc/kernels/role3_finalize.cpp
        csrc/runtime/green_ctx_pair.cpp
        csrc/runtime/shmem_workspace.cpp
    )
    target_link_libraries(test_cpu_twin_debug_cann PRIVATE tikicpulib pthread)

elseif(RUN_MODE STREQUAL "npu")
    message(STATUS ">>> Building ascend_gc_moe in CANN 8.5.2 ASCEND_NPU (dav-c220 / 910C) mode <<<")
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    else()
        set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
    endif()
    if(NOT DEFINED ENV{SHMEM_HOME})
        set(SHMEM_HOME "/usr/local/Ascend/cann-shmem")
    else()
        set(SHMEM_HOME "$ENV{SHMEM_HOME}")
    endif()

    add_compile_definitions(ASCEND_NPU USE_ACLSHMEM_DEVICE_API)
    include_directories(
        ${ASCEND_HOME_PATH}/include
        ${SHMEM_HOME}/include
    )
    link_directories(
        ${ASCEND_HOME_PATH}/lib64
        ${SHMEM_HOME}/lib
    )

    # Compile Stage-0 Green Context Co-Residency Probe via bisheng / ascendc_add_library
    find_package(ASC REQUIRED)
    ascendc_add_library(gc_moe_kernels STATIC
        csrc/kernels/role1_dispatch.cpp
        csrc/kernels/role2_compute.cpp
        csrc/kernels/role12_spatial.cpp
        csrc/kernels/role3_finalize.cpp
    )
    add_ops_compile_options(gc_moe_kernels OPTIONS --cce-aicore-arch=dav-c220 -O3)

    ascendc_add_library(probe_kernels STATIC
        csrc/kernels/probe_kernels.cpp
    )
    add_ops_compile_options(probe_kernels OPTIONS --cce-aicore-arch=dav-c220 -O2)

    add_executable(probe_green_context_npu tests/probe_green_context.cpp)
    target_link_libraries(probe_green_context_npu PRIVATE probe_kernels ascendcl runtime pthread)
endif()
