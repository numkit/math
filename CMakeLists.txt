cmake_minimum_required(VERSION 3.20)
project(numkit_math VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Google Highway SIMD acceleration" ON)
option(NUMKIT_WITH_THREADS "Enable multi-threaded parallel execution" ON)
option(NUMKIT_MATH_BUILD_TESTS "Build numkit_math C++ unit tests" ON)

include(FetchContent)

if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/numkit_value)
    else()
        FetchContent_Declare(
            numkit_value
            GIT_REPOSITORY https://github.com/numkit/value.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_value)
    endif()
endif()

if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/numkit_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

foreach(_keel_pair "KEEL:keel" "KEEL_LINALG:linalg" "KEEL_VMATH:vmath" "KEEL_RANDOM:random")
    string(REPLACE ":" ";" _keel_parts "${_keel_pair}")
    list(GET _keel_parts 0 _keel_var)
    list(GET _keel_parts 1 _keel_dir)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_${_keel_var})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/${_keel_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_keel_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/${_keel_dir}" CACHE PATH "")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/${_keel_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_keel_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/${_keel_dir}" CACHE PATH "")
        endif()
    endif()
endforeach()

foreach(_stem_pair
    "STEM_SPECFUN:specfun"
    "STEM_GEOM:geom"
    "STEM_INTERP:interp"
    "STEM_QUAD:quad"
    "STEM_POLY:poly"
    "STEM_STATS:stats"
)
    string(REPLACE ":" ";" _stem_parts "${_stem_pair}")
    list(GET _stem_parts 0 _stem_var)
    list(GET _stem_parts 1 _stem_dir)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_${_stem_var})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/${_stem_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_stem_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/${_stem_dir}" CACHE PATH "")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/${_stem_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_stem_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/${_stem_dir}" CACHE PATH "")
        endif()
    endif()
endforeach()

set(KEEL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_LINALG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_VMATH_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_RANDOM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_LINALG_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
set(KEEL_LINALG_WITH_THREADS ${NUMKIT_WITH_THREADS} CACHE BOOL "" FORCE)
set(KEEL_VMATH_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
set(KEEL_VMATH_WITH_THREADS ${NUMKIT_WITH_THREADS} CACHE BOOL "" FORCE)
set(STEM_POLY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_STATS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_SPECFUN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_SPECFUN_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
set(STEM_SPECFUN_WITH_THREADS ${NUMKIT_WITH_THREADS} CACHE BOOL "" FORCE)
set(STEM_GEOM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_INTERP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_QUAD_BUILD_TESTS OFF CACHE BOOL "" FORCE)

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    FetchContent_Declare(keel GIT_REPOSITORY https://github.com/keelcpp/keel.git GIT_TAG 8fe93d397292dd3cb61f788c90e9f77fad3e4608)
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET keel::linalg)
    find_package(keel_linalg QUIET CONFIG)
    if(TARGET keel::keel_linalg AND NOT TARGET keel::linalg)
        add_library(keel::linalg ALIAS keel::keel_linalg)
    endif()
endif()
if(NOT TARGET keel::linalg)
    FetchContent_Declare(keel_linalg GIT_REPOSITORY https://github.com/keelcpp/linalg.git GIT_TAG b6ba34e30f025306c83f97f6d9a06e0897535a76)
    FetchContent_MakeAvailable(keel_linalg)
endif()

if(NOT TARGET keel::vmath)
    find_package(keel_vmath QUIET CONFIG)
    if(TARGET keel::keel_vmath AND NOT TARGET keel::vmath)
        add_library(keel::vmath ALIAS keel::keel_vmath)
    endif()
endif()
if(NOT TARGET keel::vmath)
    FetchContent_Declare(keel_vmath GIT_REPOSITORY https://github.com/keelcpp/vmath.git GIT_TAG 00d4ca82e9ef86f094a5b623545b45641ea65d7e)
    FetchContent_MakeAvailable(keel_vmath)
endif()

if(NOT TARGET keel::random)
    find_package(keel_random QUIET CONFIG)
    if(TARGET keel::keel_random AND NOT TARGET keel::random)
        add_library(keel::random ALIAS keel::keel_random)
    endif()
endif()
if(NOT TARGET keel::random)
    FetchContent_Declare(keel_random GIT_REPOSITORY https://github.com/keelcpp/random.git GIT_TAG de288bc8102defddaad1999214636d1626567bc8)
    FetchContent_MakeAvailable(keel_random)
endif()

if(NOT TARGET stem::poly)
    find_package(stem_poly QUIET CONFIG)
    if(TARGET stem::stem_poly AND NOT TARGET stem::poly)
        add_library(stem::poly ALIAS stem::stem_poly)
    endif()
endif()
if(NOT TARGET stem::poly)
    FetchContent_Declare(stem_poly GIT_REPOSITORY https://github.com/stemcpp/poly.git GIT_TAG 19ced6cd40514f609815fb275b015a35a495fefb)
    FetchContent_MakeAvailable(stem_poly)
endif()

if(NOT TARGET stem::interp)
    find_package(stem_interp QUIET CONFIG)
    if(TARGET stem::stem_interp AND NOT TARGET stem::interp)
        add_library(stem::interp ALIAS stem::stem_interp)
    endif()
endif()
if(NOT TARGET stem::interp)
    FetchContent_Declare(stem_interp GIT_REPOSITORY https://github.com/stemcpp/interp.git GIT_TAG 7c402b44b29d431872cdf1a98f3b4bcb702f0a60)
    FetchContent_MakeAvailable(stem_interp)
endif()

if(NOT TARGET stem::quad)
    find_package(stem_quad QUIET CONFIG)
    if(TARGET stem::stem_quad AND NOT TARGET stem::quad)
        add_library(stem::quad ALIAS stem::stem_quad)
    endif()
endif()
if(NOT TARGET stem::quad)
    FetchContent_Declare(stem_quad GIT_REPOSITORY https://github.com/stemcpp/quad.git GIT_TAG 1a973f15eefb042fde1d3abc6871cee0402f08fe)
    FetchContent_MakeAvailable(stem_quad)
endif()

if(NOT TARGET stem::geom)
    find_package(stem_geom QUIET CONFIG)
    if(TARGET stem::stem_geom AND NOT TARGET stem::geom)
        add_library(stem::geom ALIAS stem::stem_geom)
    endif()
endif()
if(NOT TARGET stem::geom)
    FetchContent_Declare(stem_geom GIT_REPOSITORY https://github.com/stemcpp/geom.git GIT_TAG 0fc668b3484ab01c6c03ef08291f597540a36842)
    FetchContent_MakeAvailable(stem_geom)
endif()

if(NOT TARGET stem::specfun)
    find_package(stem_specfun QUIET CONFIG)
    if(TARGET stem::stem_specfun AND NOT TARGET stem::specfun)
        add_library(stem::specfun ALIAS stem::stem_specfun)
    endif()
endif()
if(NOT TARGET stem::specfun)
    FetchContent_Declare(stem_specfun GIT_REPOSITORY https://github.com/stemcpp/specfun.git GIT_TAG 76d8c84560169d99bbebc43bf99e3f1c531e977d)
    FetchContent_MakeAvailable(stem_specfun)
endif()

if(NOT TARGET stem::stats)
    find_package(stem_stats QUIET CONFIG)
    if(TARGET stem::stem_stats AND NOT TARGET stem::stats)
        add_library(stem::stats ALIAS stem::stem_stats)
    endif()
endif()
if(NOT TARGET stem::stats)
    FetchContent_Declare(stem_stats GIT_REPOSITORY https://github.com/stemcpp/stats.git GIT_TAG 28e95a8d69a75a2da4daf74210507f58f2ebb4d3)
    FetchContent_MakeAvailable(stem_stats)
endif()

add_library(numkit_math STATIC
    src/poly.cpp
    src/interp.cpp
    src/interp_grid.cpp
    src/interp_extra.cpp
    src/interpolant_classes.cpp
    src/integral.cpp
    src/quad.cpp
    src/gradient.cpp
    src/geom.cpp
    src/specfun.cpp
    src/combinatorics.cpp
    src/rat.cpp
    src/sets.cpp
    src/hist.cpp
    src/discretize.cpp
    src/group.cpp
    src/ops_arith.cpp
    src/ops_unary.cpp
    src/ops_cmp.cpp
    src/ops_logical.cpp
    src/ops_pow.cpp
    src/ops_bitwise.cpp
    src/elfun_trig_primary.cpp
    src/elfun_trig_recip.cpp
    src/elfun_coord.cpp
    src/elfun_exp.cpp
    src/elfun_pow.cpp
    src/elfun_complex.cpp
    src/elfun_modrem.cpp
    src/elfun_rounding.cpp
    src/reduce_sum_mean.cpp
    src/reduce_nan_opts.cpp
    src/reduce_minmax_unary.cpp
    src/reduce_minmax_opts.cpp
    src/reduce_cum.cpp
    src/reduce_cum_opts.cpp
    src/reduce_diff.cpp
    src/reduce_logical.cpp
    src/reduce_grids.cpp
    src/rng.cpp
    src/rng_ops.cpp
    src/rng_stream.cpp
    src/datatypes_math.cpp
    src/elmat_math.cpp
    src/surface_math.cpp
    src/array_dispatch.cpp
    src/math_help.cpp
    src/module.cpp
)
add_library(numkit::math ALIAS numkit_math)

target_compile_definitions(numkit_math PUBLIC NUMKIT_MATH_STATIC=1)

target_include_directories(numkit_math
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_math
    PUBLIC
        numkit_value
        numkit_sys
    PRIVATE
        keel::keel
        keel::linalg
        keel::vmath
        keel::random
        stem::poly
        stem::interp
        stem::quad
        stem::geom
        stem::specfun
        stem::stats
)

if(MSVC)
    target_compile_options(numkit_math PRIVATE /W4 /MP /bigobj)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X64")
        target_compile_options(numkit_math PRIVATE /arch:AVX2)
    endif()
else()
    target_compile_options(numkit_math PRIVATE -Wall -Wextra -fPIC)
endif()

if(NUMKIT_MATH_BUILD_TESTS AND NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(numkit_math_test
        tests/cpp_api_test.cpp
        tests/ops_elfun_test.cpp
        tests/datafun_rng_test.cpp
    )
    target_link_libraries(numkit_math_test PRIVATE numkit_math GTest::gtest_main)
    if(MSVC)
        target_compile_options(numkit_math_test PRIVATE /W4 /MP /bigobj)
    endif()
    add_test(NAME numkit_math_test COMMAND numkit_math_test)
endif()
