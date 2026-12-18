cmake_minimum_required(VERSION 3.18)
project(ascend_gc_moe LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# RUN_MODE 运行模式说明：
#   sim -> HOST_NATIVE_SIM（零依赖 C++20 多线程达芬奇架构仿真）
#   cpu -> ASCENDC_CPU_DEBUG（CANN 8.5.2 官方 tikicpulib CPU 孪生调试）
#   npu -> ASCEND_NPU（昇腾 910C NPU 实卡编译，ascendc.cmake + cann-shmem）
set(RUN_MODE "sim" CACHE STRING "Build mode: sim | cpu | npu")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime
)

# 自动解析 cpu/npu 模式所需的 CANN 根目录、tikcfw、tikicpulib 与 SOC_VERSION
function(ascend_gc_resolve_cann_paths)
    set(_cand_roots "")
    if(DEFINED ASCEND_CANN_PACKAGE_PATH AND EXISTS "${ASCEND_CANN_PACKAGE_PATH}")
        list(APPEND _cand_roots "${ASCEND_CANN_PACKAGE_PATH}")
    endif()
    if(DEFINED ASCEND_HOME_PATH AND EXISTS "${ASCEND_HOME_PATH}")
        list(APPEND _cand_roots "${ASCEND_HOME_PATH}")
    endif()
    foreach(_env_var ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_CANN_PACKAGE_PATH)
        if(DEFINED ENV{${_env_var}} AND EXISTS "$ENV{${_env_var}}")
            list(APPEND _cand_roots "$ENV{${_env_var}}")
        endif()
    endforeach()
    list(APPEND _cand_roots
        "/usr/local/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/cann"
        "$ENV{HOME}/Ascend/ascend-toolkit/latest"
    )

    set(_resolved_cann "")
    foreach(_p IN LISTS _cand_roots)
        if(EXISTS "${_p}")
            set(_resolved_cann "${_p}")
            break()
        endif()
    endforeach()
    if(NOT _resolved_cann OR NOT EXISTS "${_resolved_cann}")
        message(FATAL_ERROR "CANN toolkit directory not found. Set ASCEND_HOME_PATH or source set_env.sh.")
    endif()

    set(ASCEND_HOME_PATH "${_resolved_cann}" CACHE PATH "Ascend CANN toolkit root" FORCE)
    set(ASCEND_CANN_PACKAGE_PATH "${_resolved_cann}" CACHE PATH "Ascend CANN package path" FORCE)
    set(ASCEND_HOME_PATH "${_resolved_cann}" PARENT_SCOPE)
    set(ASCEND_CANN_PACKAGE_PATH "${_resolved_cann}" PARENT_SCOPE)

    # 定位 ascendc_kernel_cmake 目录
    set(_cmake_dir "")
    foreach(_sub
        "tools/tikcpp/ascendc_kernel_cmake"
        "compiler/tikcpp/ascendc_kernel_cmake"
        "aarch64-linux/tikcpp/ascendc_kernel_cmake"
        "x86_64-linux/tikcpp/ascendc_kernel_cmake"
        "toolkit/tools/tikcpp/ascendc_kernel_cmake"
    )
        if(EXISTS "${_resolved_cann}/${_sub}/ascendc.cmake")
            set(_cmake_dir "${_resolved_cann}/${_sub}")
            break()
        endif()
    endforeach()
    set(ASCENDC_CMAKE_DIR "${_cmake_dir}" PARENT_SCOPE)

    # 定位 kernel_operator.h (tikcfw)
    find_path(_tikcfw_dir
        NAMES kernel_operator.h
        PATHS
            "${_resolved_cann}/compiler/tikcpp/tikcfw"
            "${_resolved_cann}/tools/tikcpp/tikcfw"
            "${_resolved_cann}/include/tikcpp/tikcfw"
            "${_resolved_cann}/aarch64-linux/tikcpp/tikcfw"
            "${_resolved_cann}/x86_64-linux/tikcpp/tikcfw"
            "${_resolved_cann}/tools/tikicpulib/lib/include"
        NO_DEFAULT_PATH
    )
    if(NOT _tikcfw_dir)
        file(GLOB_RECURSE _kop_found "${_resolved_cann}/**/kernel_operator.h")
        if(_kop_found)
            list(GET _kop_found 0 _kop_first)
            get_filename_component(_tikcfw_dir "${_kop_first}" DIRECTORY)
        endif()
    endif()
    set(TIKCFW_INCLUDE_DIR "${_tikcfw_dir}" PARENT_SCOPE)

    # 定位 tikicpulib.h（CPU 孪生调试库头文件）
    find_path(_tikicpu_inc
        NAMES tikicpulib.h
        PATHS
            "${_resolved_cann}/tools/tikicpulib/lib/include"
            "${_resolved_cann}/tools/tikicpulib/include"
            "${_resolved_cann}/toolkit/tools/tikicpulib/lib/include"
            "${_resolved_cann}/aarch64-linux/tools/tikicpulib/lib/include"
            "${_resolved_cann}/x86_64-linux/tools/tikicpulib/lib/include"
            "${_resolved_cann}/compiler/include"
            "${_resolved_cann}/runtime/include"
            "${_resolved_cann}/include"
        NO_DEFAULT_PATH
    )
    if(NOT _tikicpu_inc)
        file(GLOB_RECURSE _tcpu_found "${_resolved_cann}/**/tikicpulib.h")
        if(_tcpu_found)
            list(GET _tcpu_found 0 _tcpu_first)
            get_filename_component(_tikicpu_inc "${_tcpu_first}" DIRECTORY)
        endif()
    endif()
    set(TIKICPULIB_INCLUDE_DIR "${_tikicpu_inc}" PARENT_SCOPE)

    # 解析 SOC_VERSION（优先外部传入，其次 acl.get_soc_name() 探测，CPU 模式下无匹配库则回落至 Ascend910B1）
    set(_soc "")
    if(DEFINED SOC_VERSION AND NOT "${SOC_VERSION}" STREQUAL "")
        set(_soc "${SOC_VERSION}")
    elseif(DEFINED ENV{SOC_VERSION} AND NOT "$ENV{SOC_VERSION}" STREQUAL "")
        set(_soc "$ENV{SOC_VERSION}")
    else()
        execute_process(
            COMMAND python3 -c "import acl; acl.init(); s = acl.get_soc_name(); acl.finalize(); print(s)"
            OUTPUT_VARIABLE _py_soc
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        string(STRIP "${_py_soc}" _py_soc)
        if(NOT "${_py_soc}" STREQUAL "")
            set(_soc "${_py_soc}")
        endif()
    endif()

    if("${_soc}" STREQUAL "")
        set(_has_910_93 FALSE)
        foreach(_chk
            "${_resolved_cann}/tools/tikicpulib/lib/Ascend910_93"
            "${_resolved_cann}/aarch64-linux/tools/tikicpulib/lib/Ascend910_93"
            "${_resolved_cann}/x86_64-linux/tools/tikicpulib/lib/Ascend910_93"
            "${_cmake_dir}"
        )
            if(EXISTS "${_chk}")
                if("${_chk}" STREQUAL "${_cmake_dir}")
                    file(GLOB_RECURSE _93_match "${_cmake_dir}/*910_93*")
                    if(_93_match)
                        set(_has_910_93 TRUE)
                    endif()
                else()
                    set(_has_910_93 TRUE)
                endif()
            endif()
        endforeach()

        if(RUN_MODE STREQUAL "cpu")
            if(_has_910_93)
                set(_soc "Ascend910_93")
            else()
                set(_soc "Ascend910B1")
            endif()
        else()
            set(_soc "Ascend910_93")
        endif()
    elseif(RUN_MODE STREQUAL "cpu")
        # If auto-detected NPU SoC has no matching tikicpulib dir, fall back to Ascend910B1 (dav-c220 equivalent)
        set(_soc_lib_ok FALSE)
        foreach(_libbase
            "${_resolved_cann}/tools/tikicpulib/lib/${_soc}"
            "${_resolved_cann}/aarch64-linux/tools/tikicpulib/lib/${_soc}"
            "${_resolved_cann}/x86_64-linux/tools/tikicpulib/lib/${_soc}"
        )
            if(EXISTS "${_libbase}")
                set(_soc_lib_ok TRUE)
            endif()
        endforeach()
        if(NOT _soc_lib_ok AND NOT EXISTS "${_cmake_dir}/ascendc.cmake")
            set(_soc "Ascend910B1")
        endif()
    endif()

    set(SOC_VERSION "${_soc}" CACHE STRING "Target Ascend SoC version" FORCE)
    set(SOC_VERSION "${_soc}" PARENT_SCOPE)
    message(STATUS "CANN root: ${_resolved_cann} | SOC_VERSION=${_soc} | ASCENDC_CMAKE_DIR=${_cmake_dir}")
endfunction()

macro(ascend_gc_add_kernel_lib target_name)
    if(COMMAND ascendc_library)
        ascendc_library(${target_name} STATIC ${ARGN})
    elseif(COMMAND ascendc_add_library)
        ascendc_add_library(${target_name} STATIC ${ARGN})
    else()
        message(FATAL_ERROR "Neither ascendc_library nor ascendc_add_library is available from ascendc.cmake")
    endif()
endmacro()

macro(ascend_gc_kernel_defs target_name)
    if(COMMAND ascendc_compile_definitions)
        ascendc_compile_definitions(${target_name} PRIVATE ${ARGN})
    elseif(TARGET ${target_name})
        target_compile_definitions(${target_name} PRIVATE ${ARGN})
    endif()
endmacro()

macro(ascend_gc_kernel_incs target_name)
    if(COMMAND ascendc_include_directories)
        ascendc_include_directories(${target_name} PRIVATE ${ARGN})
    elseif(TARGET ${target_name})
        target_include_directories(${target_name} PRIVATE ${ARGN})
    endif()
endmacro()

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
    ascend_gc_resolve_cann_paths()

    set(_probe_kernel_srcs csrc/kernels/probe_kernels.cpp)
    set(_moe_kernel_srcs
        csrc/kernels/role1_dispatch.cpp
        csrc/kernels/role2_compute.cpp
        csrc/kernels/role12_spatial.cpp
        csrc/kernels/role3_finalize.cpp
    )

    if(ASCENDC_CMAKE_DIR AND EXISTS "${ASCENDC_CMAKE_DIR}/ascendc.cmake")
        include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
        ascend_gc_add_kernel_lib(probe_kernels_cpu ${_probe_kernel_srcs})
        ascend_gc_add_kernel_lib(gc_moe_kernels_cpu ${_moe_kernel_srcs})

        ascend_gc_kernel_defs(probe_kernels_cpu ASCENDC_CPU_DEBUG __CCE_KT_TEST__=1 ASCENDC_KERNEL_SOURCE)
        ascend_gc_kernel_defs(gc_moe_kernels_cpu ASCENDC_CPU_DEBUG __CCE_KT_TEST__=1 ASCENDC_KERNEL_SOURCE)
        if(TIKCFW_INCLUDE_DIR)
            ascend_gc_kernel_incs(probe_kernels_cpu ${TIKCFW_INCLUDE_DIR})
            ascend_gc_kernel_incs(gc_moe_kernels_cpu ${TIKCFW_INCLUDE_DIR})
        endif()
        if(TIKICPULIB_INCLUDE_DIR)
            ascend_gc_kernel_incs(probe_kernels_cpu ${TIKICPULIB_INCLUDE_DIR})
            ascend_gc_kernel_incs(gc_moe_kernels_cpu ${TIKICPULIB_INCLUDE_DIR})
        endif()
    else()
        list(APPEND CMAKE_PREFIX_PATH
            "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake"
            "${ASCEND_HOME_PATH}/aarch64-linux/tools/tikicpulib/lib/cmake"
            "${ASCEND_HOME_PATH}/x86_64-linux/tools/tikicpulib/lib/cmake"
        )
        find_package(tikicpulib REQUIRED)

        set(_tikicpu_target "")
        string(TOLOWER "${SOC_VERSION}" _soc_lower)
        foreach(_cand
            "tikicpulib::${SOC_VERSION}"
            "tikicpulib::${_soc_lower}"
            "tikicpulib::Ascend910_93"
            "tikicpulib::ascend910_93"
            "tikicpulib::Ascend910B1"
            "tikicpulib::ascend910b1"
            "tikicpulib::Ascend910B"
            "tikicpulib::ascend910b"
        )
            if(TARGET "${_cand}")
                set(_tikicpu_target "${_cand}")
                break()
            endif()
        endforeach()
        if(NOT _tikicpu_target AND tikicpulib_DIR)
            file(GLOB _tcmake "${tikicpulib_DIR}/*.cmake")
            foreach(_f IN LISTS _tcmake)
                file(READ "${_f}" _content)
                string(REGEX MATCHALL "tikicpulib::[A-Za-z0-9_]+" _matches "${_content}")
                foreach(_m IN LISTS _matches)
                    if(TARGET "${_m}")
                        set(_tikicpu_target "${_m}")
                        break()
                    endif()
                endforeach()
                if(_tikicpu_target)
                    break()
                endif()
            endforeach()
        endif()
        if(NOT _tikicpu_target)
            message(FATAL_ERROR "Could not locate any tikicpulib::<soc> target in ${tikicpulib_DIR}")
        endif()
        message(STATUS "Fallback tikicpulib target: ${_tikicpu_target}")

        add_library(probe_kernels_cpu STATIC ${_probe_kernel_srcs})
        add_library(gc_moe_kernels_cpu STATIC ${_moe_kernel_srcs})
        foreach(_klib probe_kernels_cpu gc_moe_kernels_cpu)
            target_compile_definitions(${_klib} PRIVATE ASCENDC_CPU_DEBUG __CCE_KT_TEST__=1 ASCENDC_KERNEL_SOURCE)
            if(TIKCFW_INCLUDE_DIR)
                target_include_directories(${_klib} PRIVATE ${TIKCFW_INCLUDE_DIR})
            endif()
            if(TIKICPULIB_INCLUDE_DIR)
                target_include_directories(${_klib} PRIVATE ${TIKICPULIB_INCLUDE_DIR})
            endif()
            target_link_libraries(${_klib} PUBLIC ${_tikicpu_target})
        endforeach()
    endif()

    # Host 侧可执行目标：仅定义 ASCENDC_CPU_DEBUG（不注入 ASCENDC_KERNEL_SOURCE），确保 Host 编译单元不拉入 kernel_operator.h
    add_executable(probe_green_context_cpu
        tests/probe_green_context.cpp
    )
    target_compile_definitions(probe_green_context_cpu PRIVATE ASCENDC_CPU_DEBUG __CCE_KT_TEST__=1)
    target_include_directories(probe_green_context_cpu PRIVATE
        ${TIKICPULIB_INCLUDE_DIR}
        ${ASCEND_HOME_PATH}/include
    )
    target_link_libraries(probe_green_context_cpu PRIVATE probe_kernels_cpu pthread)

    add_executable(test_cpu_twin_debug_cann
        tests/test_cpu_twin_debug.cpp
        csrc/kernels/weight_prepack.cpp
        csrc/runtime/green_ctx_pair.cpp
        csrc/runtime/shmem_workspace.cpp
    )
    target_compile_definitions(test_cpu_twin_debug_cann PRIVATE ASCENDC_CPU_DEBUG __CCE_KT_TEST__=1)
    target_include_directories(test_cpu_twin_debug_cann PRIVATE
        ${TIKICPULIB_INCLUDE_DIR}
        ${ASCEND_HOME_PATH}/include
    )
    target_link_libraries(test_cpu_twin_debug_cann PRIVATE gc_moe_kernels_cpu pthread)

elseif(RUN_MODE STREQUAL "npu")
    message(STATUS ">>> Building ascend_gc_moe in CANN 8.5.2 ASCEND_NPU (dav-c220 / 910C) mode <<<")
    ascend_gc_resolve_cann_paths()

    set(_shmem_home "")
    if(DEFINED SHMEM_HOME AND EXISTS "${SHMEM_HOME}")
        set(_shmem_home "${SHMEM_HOME}")
    elseif(DEFINED ENV{SHMEM_HOME} AND EXISTS "$ENV{SHMEM_HOME}")
        set(_shmem_home "$ENV{SHMEM_HOME}")
    elseif(DEFINED ENV{ACLSHMEM_HOME_PATH} AND EXISTS "$ENV{ACLSHMEM_HOME_PATH}")
        set(_shmem_home "$ENV{ACLSHMEM_HOME_PATH}")
    elseif(EXISTS "${ASCEND_HOME_PATH}/shmem")
        set(_shmem_home "${ASCEND_HOME_PATH}/shmem")
    else()
        set(_shmem_home "/usr/local/Ascend/cann-shmem")
    endif()
    set(SHMEM_HOME "${_shmem_home}" CACHE PATH "cann-shmem root directory" FORCE)

    find_library(ACLSHMEM_LIB
        NAMES aclshmem shmem
        PATHS "${SHMEM_HOME}/lib" "${SHMEM_HOME}/lib64"
    )
    message(STATUS "SHMEM_HOME=${SHMEM_HOME} | ACLSHMEM_LIB=${ACLSHMEM_LIB}")

    if(ASCENDC_CMAKE_DIR AND EXISTS "${ASCENDC_CMAKE_DIR}/ascendc.cmake")
        include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
    else()
        find_package(ASC REQUIRED)
    endif()

    ascend_gc_add_kernel_lib(gc_moe_kernels
        csrc/kernels/role1_dispatch.cpp
        csrc/kernels/role2_compute.cpp
        csrc/kernels/role12_spatial.cpp
        csrc/kernels/role3_finalize.cpp
    )
    ascend_gc_kernel_defs(gc_moe_kernels ASCEND_NPU USE_ACLSHMEM_DEVICE_API ASCENDC_KERNEL_SOURCE)
    ascend_gc_kernel_incs(gc_moe_kernels ${SHMEM_HOME}/include)
    if(COMMAND add_ops_compile_options)
        add_ops_compile_options(gc_moe_kernels OPTIONS --cce-aicore-arch=dav-c220 -O3)
    endif()

    ascend_gc_add_kernel_lib(probe_kernels
        csrc/kernels/probe_kernels.cpp
    )
    ascend_gc_kernel_defs(probe_kernels ASCEND_NPU ASCENDC_KERNEL_SOURCE)
    if(COMMAND add_ops_compile_options)
        add_ops_compile_options(probe_kernels OPTIONS --cce-aicore-arch=dav-c220 -O2)
    endif()

    add_executable(probe_green_context_npu tests/probe_green_context.cpp)
    target_compile_definitions(probe_green_context_npu PRIVATE ASCEND_NPU)
    target_include_directories(probe_green_context_npu PRIVATE
        ${ASCEND_HOME_PATH}/include
        ${ASCEND_HOME_PATH}/runtime/include
    )
    target_link_directories(probe_green_context_npu PRIVATE
        ${ASCEND_HOME_PATH}/lib64
        ${ASCEND_HOME_PATH}/runtime/lib64
    )
    target_link_libraries(probe_green_context_npu PRIVATE probe_kernels ascendcl runtime pthread)
endif()
