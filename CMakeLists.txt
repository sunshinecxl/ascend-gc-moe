cmake_minimum_required(VERSION 3.18)
project(ascend_gc_moe LANGUAGES CXX)

# CANN 8.5.2 ascendc.cmake 在生成 <target>_merge_obj 规则时会传入 `--build-type ${CMAKE_BUILD_TYPE}`；
# 若 CMAKE_BUILD_TYPE 为空会导致 merge_mix_obj.sh 参数缺失报 Error 1，默认强制设为 Release。
if(NOT CMAKE_BUILD_TYPE OR "${CMAKE_BUILD_TYPE}" STREQUAL "")
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release or Debug)" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# NPU 算子静态库需带 -fPIC，确保能被链接进 torch_npu C++ 扩展共享库
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# RUN_MODE 运行模式说明：
#   sim -> HOST_NATIVE_SIM（零依赖 C++17 多线程达芬奇架构仿真）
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
    if(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/Ascend")
        file(GLOB _conda_cann_globs "$ENV{CONDA_PREFIX}/Ascend/cann-*")
        list(SORT _conda_cann_globs ORDER DESCENDING)
        list(APPEND _cand_roots ${_conda_cann_globs}
            "$ENV{CONDA_PREFIX}/Ascend/cann"
            "$ENV{CONDA_PREFIX}/Ascend/ascend-toolkit/latest"
        )
    endif()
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
    if(NOT _cmake_dir)
        file(GLOB_RECURSE _ac_found "${_resolved_cann}/**/ascendc.cmake")
        if(_ac_found)
            list(GET _ac_found 0 _ac_first)
            get_filename_component(_cmake_dir "${_ac_first}" DIRECTORY)
        endif()
    endif()
    set(ASCENDC_CMAKE_DIR "${_cmake_dir}" PARENT_SCOPE)

    # 定位 kernel_operator.h (tikcfw)
    find_path(_tikcfw_dir
        NAMES kernel_operator.h
        PATHS
            "${_resolved_cann}/compiler/tikcpp/tikcfw"
            "${_resolved_cann}/tools/tikcpp/tikcfw"
            "${_resolved_cann}/toolkit/tools/tikcpp/tikcfw"
            "${_resolved_cann}/include/tikcpp/tikcfw"
            "${_resolved_cann}/aarch64-linux/tikcpp/tikcfw"
            "${_resolved_cann}/x86_64-linux/tikcpp/tikcfw"
            "${_resolved_cann}/tools/tikicpulib/lib/include"
            "${_resolved_cann}/toolkit/tools/tikicpulib/lib/include"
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

    # 解析 SOC_VERSION（优先外部传入，其次 acl.get_soc_name() 探测；探测时显式屏蔽 slog stdout 防止污染版本号）
    set(_soc "")
    if(DEFINED SOC_VERSION AND NOT "${SOC_VERSION}" STREQUAL "")
        set(_soc "${SOC_VERSION}")
    elseif(DEFINED ENV{SOC_VERSION} AND NOT "$ENV{SOC_VERSION}" STREQUAL "")
        set(_soc "$ENV{SOC_VERSION}")
    else()
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E env ASCEND_SLOG_PRINT_TO_STDOUT=0 ASCEND_GLOBAL_EVENT_ENABLE=0
                    python3 -c "import acl; acl.init(); s = acl.get_soc_name(); acl.finalize(); print('__GC_SOC__=' + str(s))"
            OUTPUT_VARIABLE _py_soc
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(_py_soc MATCHES "__GC_SOC__=([A-Za-z0-9_\\-]+)")
            set(_soc "${CMAKE_MATCH_1}")
        endif()
    endif()
    string(STRIP "${_soc}" _soc)

    if("${_soc}" STREQUAL "")
        set(_has_910_93 FALSE)
        foreach(_chk
            "${_resolved_cann}/tools/tikicpulib/lib/Ascend910_93"
            "${_resolved_cann}/toolkit/tools/tikicpulib/lib/Ascend910_93"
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
                set(_soc "Ascend910_9362")
            else()
                set(_soc "Ascend910B1")
            endif()
        else()
            set(_soc "Ascend910_9362")
        endif()
    elseif(RUN_MODE STREQUAL "cpu")
        set(_soc_lib_ok FALSE)
        foreach(_libbase
            "${_resolved_cann}/tools/tikicpulib/lib/${_soc}"
            "${_resolved_cann}/toolkit/tools/tikicpulib/lib/${_soc}"
            "${_resolved_cann}/aarch64-linux/tools/tikicpulib/lib/${_soc}"
            "${_resolved_cann}/x86_64-linux/tools/tikicpulib/lib/${_soc}"
        )
            if(EXISTS "${_libbase}")
                set(_soc_lib_ok TRUE)
            endif()
        endforeach()
        if(NOT _soc_lib_ok AND EXISTS "${_resolved_cann}/toolkit/tools/tikicpulib/lib/cmake/tikicpulib-config.cmake")
            set(_soc_lib_ok TRUE)
        endif()
        if(NOT _soc_lib_ok AND NOT EXISTS "${_cmake_dir}/ascendc.cmake")
            set(_soc "Ascend910B1")
        endif()
    endif()

    set(SOC_VERSION "${_soc}" CACHE STRING "Target Ascend SoC version" FORCE)
    set(SOC_VERSION "${_soc}" PARENT_SCOPE)
    message(STATUS "CANN root: ${_resolved_cann} | SOC_VERSION=${_soc} | ASCENDC_CMAKE_DIR=${_cmake_dir}")
endfunction()

macro(ascend_gc_add_kernel_lib target_name lib_type)
    # 始终将核函数源文件路径规范为绝对路径：CANN 8.5.2 <target>_host 按绝对路径安装 objects/host_bisheng_obj/<abs>.o，
    # 若直接传入相对子目录路径会导致 <target>_merge_obj 按相对路径查找 .o 文件失败（build.make:70 Error 1）
    set(_abs_kernel_srcs "")
    foreach(_ksrc ${ARGN})
        get_filename_component(_ksrc_abs "${_ksrc}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        list(APPEND _abs_kernel_srcs "${_ksrc_abs}")
    endforeach()
    if(COMMAND ascendc_library)
        ascendc_library(${target_name} ${lib_type} ${_abs_kernel_srcs})
    elseif(COMMAND ascendc_add_library)
        ascendc_add_library(${target_name} ${lib_type} ${_abs_kernel_srcs})
    else()
        message(FATAL_ERROR "Neither ascendc_library nor ascendc_add_library is available from ascendc.cmake")
    endif()
    # 修复 CANN 8.5.2 ascendc.cmake 在并行构建下 <target>_merge_obj 早于 <target>_host 安装完成触发的竞态失败
    if(TARGET ${target_name}_merge_obj AND TARGET ${target_name}_host)
        add_dependencies(${target_name}_merge_obj ${target_name}_host)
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
        csrc/kernels/probe_comp_kernel.cpp
    )
    add_executable(test_cpu_twin_debug
        tests/test_cpu_twin_debug.cpp
        csrc/kernels/weight_prepack.cpp
        csrc/runtime/green_ctx_pair.cpp
        csrc/runtime/shmem_workspace.cpp
    )

elseif(RUN_MODE STREQUAL "cpu")
    message(STATUS ">>> Building ascend_gc_moe in CANN ASCENDC_CPU_DEBUG mode <<<")
    ascend_gc_resolve_cann_paths()

    set(_probe_kernel_srcs
        csrc/kernels/probe_kernels.cpp
        csrc/kernels/probe_comp_kernel.cpp
    )
    set(_moe_kernel_srcs
        csrc/kernels/role1_dispatch.cpp
        csrc/kernels/role2_compute.cpp
        csrc/kernels/role12_spatial.cpp
        csrc/kernels/role3_finalize.cpp
    )

    # 定位原始 tikicpulib-config.cmake 并做构建期内联防重打补丁：
    # CANN 8.5.2 自带的 tikicpulib-config.cmake 存在无 if(NOT TARGET) 保护的重复 ALIAS 目标（如 bs9sx2aa / mc61am21aa），
    # 且 ascendc_library 每次调用都会重调 find_package(tikicpulib)；CPU 模式下直接加载单次清洗后的配置文件。
    find_file(_orig_tikicpu_cfg
        NAMES tikicpulib-config.cmake tikicpulibConfig.cmake
        PATHS
            "${ASCEND_HOME_PATH}/toolkit/tools/tikicpulib/lib/cmake"
            "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake"
            "${ASCEND_HOME_PATH}/aarch64-linux/tools/tikicpulib/lib/cmake"
            "${ASCEND_HOME_PATH}/x86_64-linux/tools/tikicpulib/lib/cmake"
        NO_DEFAULT_PATH
    )
    if(NOT _orig_tikicpu_cfg)
        file(GLOB_RECURSE _cfg_found "${ASCEND_HOME_PATH}/**/tikicpulib-config.cmake" "${ASCEND_HOME_PATH}/**/tikicpulibConfig.cmake")
        if(_cfg_found)
            list(GET _cfg_found 0 _orig_tikicpu_cfg)
        endif()
    endif()
    if(NOT _orig_tikicpu_cfg OR NOT EXISTS "${_orig_tikicpu_cfg}")
        message(FATAL_ERROR "Could not locate tikicpulib-config.cmake under ${ASCEND_HOME_PATH}")
    endif()

    get_filename_component(_orig_tikicpu_dir "${_orig_tikicpu_cfg}" DIRECTORY)
    file(READ "${_orig_tikicpu_cfg}" _tiki_raw)
    string(REPLACE "\${CMAKE_CURRENT_LIST_DIR}" "${_orig_tikicpu_dir}" _tiki_patched "${_tiki_raw}")
    string(REPLACE "\${CMAKE_CURRENT_LIST_FILE}" "${_orig_tikicpu_cfg}" _tiki_patched "${_tiki_patched}")
    string(REGEX REPLACE
        "(^|[\r\n])([ \t]*)add_library[ \t]*\\([ \t]*([^ \t\r\n()]+)[ \t]+ALIAS[ \t]+([^ \t\r\n()]+)[ \t]*\\)"
        "\\1\\2if(NOT TARGET \\3)\n\\2  add_library(\\3 ALIAS \\4)\n\\2endif()"
        _tiki_patched "${_tiki_patched}")
    string(REGEX REPLACE
        "(^|[\r\n])([ \t]*)add_library[ \t]*\\([ \t]*([^ \t\r\n()]+)[ \t]+(SHARED|STATIC|INTERFACE|UNKNOWN)[ \t]+IMPORTED([^()\r\n]*)\\)"
        "\\1\\2if(NOT TARGET \\3)\n\\2  add_library(\\3 \\4 IMPORTED\\5)\n\\2endif()"
        _tiki_patched "${_tiki_patched}")

    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/patched_tikicpulib")
    set(_patched_tikicpu_cfg "${CMAKE_BINARY_DIR}/patched_tikicpulib/tikicpulib-config.cmake")
    file(WRITE "${_patched_tikicpu_cfg}" "${_tiki_patched}")
    if(NOT DEFINED _ASCEND_GC_TIKICPULIB_INCLUDED)
        set(_ASCEND_GC_TIKICPULIB_INCLUDED TRUE)
        include("${_patched_tikicpu_cfg}")
    endif()

    # 解析匹配当前 SOC_VERSION 的 tikicpulib 目标
    set(_tikicpu_target "")
    string(TOLOWER "${SOC_VERSION}" _soc_lower)
    foreach(_cand
        "tikicpulib::${SOC_VERSION}"
        "tikicpulib::${_soc_lower}"
        "tikicpulib::Ascend910_9391"
        "tikicpulib::Ascend910_9381"
        "tikicpulib::Ascend910_9392"
        "tikicpulib::Ascend910_9382"
        "tikicpulib::Ascend910_9372"
        "tikicpulib::Ascend910_9362"
        "tikicpulib::Ascend910_93"
        "tikicpulib::Ascend910B1"
        "tikicpulib::ascend910B1"
        "tikicpulib::Ascend910B"
    )
        if(TARGET "${_cand}")
            set(_tikicpu_target "${_cand}")
            break()
        endif()
    endforeach()
    if(NOT _tikicpu_target)
        string(REGEX MATCHALL "tikicpulib::[A-Za-z0-9_\\-]+" _matches "${_tiki_patched}")
        foreach(_m IN LISTS _matches)
            if(TARGET "${_m}")
                set(_tikicpu_target "${_m}")
                break()
            endif()
        endforeach()
    endif()
    if(NOT _tikicpu_target)
        message(FATAL_ERROR "Could not find any tikicpulib::<soc> target after loading ${_patched_tikicpu_cfg}")
    endif()
    message(STATUS "CPU Debug using patched tikicpulib (${_orig_tikicpu_cfg}) -> target: ${_tikicpu_target}")

    # Kernel 静态库：显式注入 ASCENDC_KERNEL_SOURCE=1 与 tikcfw 头路径
    set(_cpu_kernel_incs "")
    if(TIKCFW_INCLUDE_DIR)
        list(APPEND _cpu_kernel_incs "${TIKCFW_INCLUDE_DIR}")
        if(EXISTS "${TIKCFW_INCLUDE_DIR}/impl")
            list(APPEND _cpu_kernel_incs "${TIKCFW_INCLUDE_DIR}/impl")
        endif()
        if(EXISTS "${TIKCFW_INCLUDE_DIR}/interface")
            list(APPEND _cpu_kernel_incs "${TIKCFW_INCLUDE_DIR}/interface")
        endif()
    endif()
    if(TIKICPULIB_INCLUDE_DIR)
        list(APPEND _cpu_kernel_incs "${TIKICPULIB_INCLUDE_DIR}")
    endif()

    add_library(probe_kernels_cpu STATIC ${_probe_kernel_srcs})
    add_library(gc_moe_kernels_cpu STATIC ${_moe_kernel_srcs})
    foreach(_klib probe_kernels_cpu gc_moe_kernels_cpu)
        target_compile_definitions(${_klib} PRIVATE ASCENDC_CPU_DEBUG=1 __CCE_KT_TEST__=1 ASCENDC_KERNEL_SOURCE=1)
        target_compile_options(${_klib} PRIVATE -g -O2 -fPIC)
        target_include_directories(${_klib} PRIVATE ${_cpu_kernel_incs})
        target_link_libraries(${_klib} PUBLIC ${_tikicpu_target})
    endforeach()

    # Host 侧可执行目标：仅定义 ASCENDC_CPU_DEBUG=1（不注入 ASCENDC_KERNEL_SOURCE），确保 Host 编译单元不拉入 kernel_operator.h
    add_executable(probe_green_context_cpu
        tests/probe_green_context.cpp
    )
    target_compile_definitions(probe_green_context_cpu PRIVATE ASCENDC_CPU_DEBUG=1 __CCE_KT_TEST__=1)
    target_compile_options(probe_green_context_cpu PRIVATE -g -O2)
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
    target_compile_definitions(test_cpu_twin_debug_cann PRIVATE ASCENDC_CPU_DEBUG=1 __CCE_KT_TEST__=1)
    target_compile_options(test_cpu_twin_debug_cann PRIVATE -g -O2)
    target_include_directories(test_cpu_twin_debug_cann PRIVATE
        ${TIKICPULIB_INCLUDE_DIR}
        ${ASCEND_HOME_PATH}/include
    )
    target_link_libraries(test_cpu_twin_debug_cann PRIVATE gc_moe_kernels_cpu pthread)

elseif(RUN_MODE STREQUAL "npu")
    message(STATUS ">>> Building ascend_gc_moe in CANN ASCEND_NPU (dav-c220 / 910C) mode <<<")
    ascend_gc_resolve_cann_paths()

    # 单机 910C 16-Die HCCS 场景下 Device 核默认通过 peer_bases 直接执行 MTE/DCCI 访问；
    # 如需启用设备端 aclshmem RMA 接口，可显式传入 -DUSE_ACLSHMEM_DEVICE_API=ON
    option(USE_ACLSHMEM_DEVICE_API "Enable device-side aclshmem RMA API inside Ascend C kernels" OFF)

    # 汇总 cann-shmem 安装目录候选列表（覆盖官方 SHMEM_HOME_PATH、install、latest 等布局）
    set(_shmem_cands "")
    foreach(_v SHMEM_HOME SHMEM_HOME_PATH)
        if(DEFINED ${_v} AND NOT "${${_v}}" STREQUAL "" AND EXISTS "${${_v}}")
            list(APPEND _shmem_cands "${${_v}}")
        endif()
    endforeach()
    foreach(_env_v SHMEM_HOME SHMEM_HOME_PATH ACLSHMEM_HOME_PATH)
        if(DEFINED ENV{${_env_v}} AND NOT "$ENV{${_env_v}}" STREQUAL "" AND EXISTS "$ENV{${_env_v}}")
            list(APPEND _shmem_cands "$ENV{${_env_v}}")
        endif()
    endforeach()
    list(APPEND _shmem_cands
        "/usr/local/Ascend/shmem/latest"
        "/usr/local/Ascend/shmem"
        "$ENV{HOME}/Ascend/shmem/latest"
        "$ENV{HOME}/Ascend/shmem"
        "$ENV{HOME}/shmem/install"
        "$ENV{HOME}/shmem/output"
        "$ENV{HOME}/cann-shmem/install"
        "${CMAKE_CURRENT_SOURCE_DIR}/../shmem/install"
        "${CMAKE_CURRENT_SOURCE_DIR}/../cann-shmem/install"
        "${ASCEND_HOME_PATH}/shmem"
        "/usr/local/Ascend/cann-shmem"
        "${ASCEND_HOME_PATH}"
    )

    set(_shmem_existing "")
    foreach(_sc IN LISTS _shmem_cands)
        if(EXISTS "${_sc}")
            list(APPEND _shmem_existing "${_sc}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _shmem_existing)

    find_path(ACLSHMEM_INCLUDE_DIR
        NAMES aclshmem.h shmem.h
        PATHS ${_shmem_existing}
        PATH_SUFFIXES include shmem/include include/aclshmem
        NO_DEFAULT_PATH
    )
    find_library(ACLSHMEM_LIB
        NAMES aclshmem shmem
        PATHS ${_shmem_existing}
        PATH_SUFFIXES lib lib64 shmem/lib shmem/lib64
        NO_DEFAULT_PATH
    )

    set(SHMEM_HOME "" CACHE PATH "cann-shmem root directory")
    if(ACLSHMEM_INCLUDE_DIR)
        get_filename_component(_shmem_inc_parent "${ACLSHMEM_INCLUDE_DIR}" DIRECTORY)
        if(_shmem_existing)
            list(GET _shmem_existing 0 _first_shmem)
            set(SHMEM_HOME "${_first_shmem}" CACHE PATH "cann-shmem root directory" FORCE)
        else()
            set(SHMEM_HOME "${_shmem_inc_parent}" CACHE PATH "cann-shmem root directory" FORCE)
        endif()
    endif()
    message(STATUS "SHMEM_HOME=${SHMEM_HOME} | ACLSHMEM_INCLUDE_DIR=${ACLSHMEM_INCLUDE_DIR} | ACLSHMEM_LIB=${ACLSHMEM_LIB}")

    if(USE_ACLSHMEM_DEVICE_API)
        if(NOT ACLSHMEM_INCLUDE_DIR)
            message(FATAL_ERROR "USE_ACLSHMEM_DEVICE_API=ON but aclshmem.h / shmem.h was not found! Please source <cann-shmem>/set_env.sh or pass -DSHMEM_HOME=<path>.")
        endif()
        include_directories("${ACLSHMEM_INCLUDE_DIR}")
    endif()

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND AND NOT DEFINED ASCEND_PYTHON_EXECUTABLE)
        set(ASCEND_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH "Python3 executable for AscendC tools" FORCE)
    endif()

    if(ASCENDC_CMAKE_DIR AND EXISTS "${ASCENDC_CMAKE_DIR}/ascendc.cmake")
        include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
    else()
        find_package(ASC REQUIRED)
    endif()
    # ascendc.cmake 内部默认开启 CMAKE_SKIP_RPATH=TRUE，此处显式恢复以确保本地探针可执行文件写入 RPATH
    set(CMAKE_SKIP_RPATH FALSE)
    set(CMAKE_SKIP_BUILD_RPATH FALSE)

    # 将全部 6 个 Ascend C 核函数整合进单一 ascendc_library 目标，默认使用 SHARED（匹配 vllm-ascend 在 CANN 8.5 + 910C 实测规范，
    # 自动对 <target>_host ExternalProject 注入 -fPIC 并规避多 ascendc_library 实例导致的 function.cmake 冲突）
    set(GC_MOE_KERNEL_LIB_TYPE "SHARED" CACHE STRING "AscendC NPU kernel library type: SHARED | STATIC")
    ascend_gc_add_kernel_lib(gc_moe_kernels ${GC_MOE_KERNEL_LIB_TYPE}
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/role1_dispatch.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/role2_compute.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/role12_spatial.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/role3_finalize.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/probe_kernels.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/probe_comp_kernel.cpp"
    )
    if(USE_ACLSHMEM_DEVICE_API)
        ascend_gc_kernel_defs(gc_moe_kernels ASCEND_NPU USE_ACLSHMEM_DEVICE_API ASCENDC_KERNEL_SOURCE)
        ascend_gc_kernel_incs(gc_moe_kernels "${ACLSHMEM_INCLUDE_DIR}")
    else()
        ascend_gc_kernel_defs(gc_moe_kernels ASCEND_NPU ASCENDC_KERNEL_SOURCE)
    endif()

    set(_probe_inc_dirs
        "${CMAKE_BINARY_DIR}/include/gc_moe_kernels"
        "${CMAKE_BINARY_DIR}/include"
        "${CMAKE_BINARY_DIR}/auto_gen/gc_moe_kernels"
        "${CMAKE_BINARY_DIR}/auto_gen"
        "${ASCEND_HOME_PATH}/include"
        "${ASCEND_HOME_PATH}/runtime/include"
    )
    if(EXISTS "${ASCEND_HOME_PATH}/aarch64-linux/include")
        list(APPEND _probe_inc_dirs "${ASCEND_HOME_PATH}/aarch64-linux/include")
    endif()

    set(_probe_lib_dirs
        "${CMAKE_BINARY_DIR}"
        "${CMAKE_BINARY_DIR}/lib"
        "${CMAKE_BINARY_DIR}/lib64"
        "${ASCEND_HOME_PATH}/lib64"
        "${ASCEND_HOME_PATH}/runtime/lib64"
    )
    if(EXISTS "${ASCEND_HOME_PATH}/aarch64-linux/lib64")
        list(APPEND _probe_lib_dirs "${ASCEND_HOME_PATH}/aarch64-linux/lib64")
    endif()

    set(_probe_extra_libs ascendcl runtime pthread)
    foreach(_rt_dir
        "${ASCEND_HOME_PATH}/lib64"
        "${ASCEND_HOME_PATH}/runtime/lib64"
        "${ASCEND_HOME_PATH}/aarch64-linux/lib64"
    )
        if(EXISTS "${_rt_dir}/libascendc_runtime.so")
            list(APPEND _probe_extra_libs ascendc_runtime)
            break()
        endif()
    endforeach()

    add_executable(probe_green_context_npu tests/probe_green_context.cpp)
    target_compile_definitions(probe_green_context_npu PRIVATE ASCEND_NPU)
    target_include_directories(probe_green_context_npu PRIVATE ${_probe_inc_dirs})
    target_link_directories(probe_green_context_npu PRIVATE ${_probe_lib_dirs})
    set_target_properties(probe_green_context_npu PROPERTIES
        BUILD_RPATH "${CMAKE_BINARY_DIR};${CMAKE_BINARY_DIR}/lib;${CMAKE_BINARY_DIR}/lib64;${ASCEND_HOME_PATH}/lib64;${ASCEND_HOME_PATH}/runtime/lib64;${ASCEND_HOME_PATH}/aarch64-linux/lib64"
    )
    # 通过链接器直传 -Wl,-rpath 与 --disable-new-dtags，绕过任何 CMake RPATH 裁剪规则
    target_link_options(probe_green_context_npu PRIVATE
        "-Wl,--disable-new-dtags"
        "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib"
        "-Wl,-rpath,${CMAKE_BINARY_DIR}"
        "-Wl,-rpath,${ASCEND_HOME_PATH}/lib64"
        "-Wl,-rpath,${ASCEND_HOME_PATH}/runtime/lib64"
        "-Wl,-rpath,${ASCEND_HOME_PATH}/aarch64-linux/lib64"
    )
    target_link_libraries(probe_green_context_npu PRIVATE gc_moe_kernels ${_probe_extra_libs})
endif()
