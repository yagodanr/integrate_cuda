cmake_minimum_required(VERSION 3.18)   # 3.18+ for native CUDA support in CMake

#! Check every comment after the "#!"

#  It is used as your project's main executable name.
set(PROJECT_NAME integrate)
project(${PROJECT_NAME} C CXX CUDA)    # <<< added CUDA language

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)            # CUDA device code uses C++17

# Let CMake auto-detect the GPU on the build machine.
# Override on the command line if cross-compiling:
#   cmake -DCMAKE_CUDA_ARCHITECTURES=86 ...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native) # "native" requires CMake >= 3.24;
                                         # fall back to e.g. "75;80;86" if older
endif()

##########################################################
# User configurable options of the template
##########################################################
set(WARNINGS_AS_ERRORS OFF)
set(ENABLE_PVS_STUDIO OFF)
set(ENABLE_UBSan OFF)
set(ENABLE_ASAN OFF)
set(ENABLE_TSan OFF)
set(ENABLE_MSAN OFF)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "Debug build selected")
    set(ENABLE_PVS_STUDIO OFF)
    set(ENABLE_UBSan ON)
    set(ENABLE_ASAN ON)
    set(ENABLE_MSAN ON)
    add_compile_definitions(DEBUG)
endif()

# Warnings as errors should be imported here -- do not move this line
include(cmake/CompilerWarnings.cmake)

include(FetchContent)
FetchContent_Declare(
    tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG v3.4.0
)
FetchContent_MakeAvailable(tomlplusplus)

##########################################################
# Project files, packages, libraries and so on
##########################################################

# CUDAToolkit provides cuda_runtime headers and nvcc paths
find_package(CUDAToolkit REQUIRED)

add_executable(integrate_parallel
    src/integrate_parallel.cpp
    src/integrate.cu                      # compiled by nvcc automatically
)

# CompilerWarnings.cmake adds GCC-specific flags (e.g. -Werror=vla) to
# COMPILE_OPTIONS without restricting them to C/CXX.  nvcc sees those flags
# and immediately aborts.  Fix: scrape out every option that was appended,
# then re-apply it wrapped in a $<COMPILE_LANGUAGE:C,CXX> guard so it is
# invisible to nvcc.
get_target_property(_all_cxx_opts integrate_parallel COMPILE_OPTIONS)
if(_all_cxx_opts)
    set_target_properties(integrate_parallel PROPERTIES COMPILE_OPTIONS "")
    foreach(_opt IN LISTS _all_cxx_opts)
        target_compile_options(integrate_parallel PRIVATE
            $<$<COMPILE_LANGUAGE:C,CXX>:${_opt}>
        )
    endforeach()
endif()

# Tell CMake this target mixes CPU and GPU translation units.
# Without this flag nvcc will not generate relocatable device code and
# the linker cannot resolve __device__ symbols across .cu/.cpp boundaries.
set_target_properties(integrate_parallel PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

#! Put path to your project headers

find_package(Threads REQUIRED)

target_include_directories(integrate_parallel PRIVATE ${Boost_INCLUDE_DIR})
target_link_libraries(integrate_parallel
    tomlplusplus::tomlplusplus
    Threads::Threads
    CUDA::cudart               # <<< links libcudart; provides cuda_runtime.h
)

target_include_directories(integrate_parallel PUBLIC include)

##########################################################
# Fixed CMakeLists.txt part
##########################################################

INSTALL(PROGRAMS
    $<TARGET_FILE:integrate_parallel>
    DESTINATION bin)

set(ALL_TARGETS
    integrate_parallel
)

include(cmake/main-config.cmake)