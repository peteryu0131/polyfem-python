################################################################################
# Check required CMake version
set(REQUIRED_CMAKE_VERSION "3.25.0")
cmake_minimum_required(VERSION ${REQUIRED_CMAKE_VERSION})

if(INPUT_POLYFEMPY_DATA_ROOT)
    if(IS_ABSOLUTE "${INPUT_POLYFEMPY_DATA_ROOT}")
        set(POLYFEMPY_DATA_ROOT "${INPUT_POLYFEMPY_DATA_ROOT}")
    else()
        set(POLYFEMPY_DATA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/${INPUT_POLYFEMPY_DATA_ROOT}")
    endif()
else()
    set(POLYFEMPY_DATA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/polyfem-data")
endif()

# Source archives ship the generated API and do not need a C++ toolchain.
if(SKBUILD_STATE STREQUAL "sdist")
    project(polyfempy LANGUAGES NONE)
else()
    project(polyfempy)
endif()
if(DEFINED ENV{CONDA_PREFIX})
    file(TO_CMAKE_PATH "$ENV{CONDA_PREFIX}" conda_prefix)
    list(PREPEND CMAKE_PREFIX_PATH "${conda_prefix}")
endif()
# pybind11 selects Python as soon as it sees the interpreter. Make the matching
# module headers available before configuring the backend's Python expressions.
if(SKBUILD_STATE STREQUAL "sdist")
    find_package(Python 3.10 COMPONENTS Interpreter REQUIRED)
else()
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
endif()
set(Python3_EXECUTABLE "${Python_EXECUTABLE}")

# Keep the old worker limit for local builds unless CMake already has a limit.
if(NOT DEFINED ENV{CMAKE_BUILD_PARALLEL_LEVEL})
    set(workers 2)
    if(DEFINED ENV{N_THREADS})
        set(workers "$ENV{N_THREADS}")
        if(NOT workers MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR "N_THREADS must be a positive integer")
        endif()
    endif()
    if(CMAKE_GENERATOR MATCHES "Ninja")
        set_property(GLOBAL APPEND PROPERTY JOB_POOLS "polyfempy_build=${workers}")
        set(CMAKE_JOB_POOL_COMPILE polyfempy_build)
        set(CMAKE_JOB_POOL_LINK polyfempy_build)
    elseif(CMAKE_GENERATOR MATCHES "Visual Studio")
        add_compile_options("/MP${workers}")
    endif()
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/polyfem/CMakeLists.txt")
    message(FATAL_ERROR "Missing PolyFEM sources. Run git submodule update --init --recursive")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_polyfem_api.py")
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python-from-jse/tools/generate_with_overrides.py")
        message(FATAL_ERROR "Missing python-from-jse. Run git submodule update --init --recursive")
    endif()
    execute_process(
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_polyfem_api.py"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMAND_ERROR_IS_FATAL ANY)
endif()
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/polyfempy/_model_builder.py")
    message(FATAL_ERROR "Missing python/polyfempy/_model_builder.py")
endif()
foreach(name IN ITEMS __init__.py generated_class.py generated_api.py relationship_store.py handle_methods.py
                      builder_api_manifest.json class_tree_manifest.json generated_api_manifest.json)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/polyfempy/generated_api/${name}")
        message(FATAL_ERROR "Missing generated API file ${name}. Initialize python-from-jse and regenerate the API.")
    endif()
endforeach()
if(SKBUILD_STATE STREQUAL "sdist")
    return()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

################################################################################

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/recipes/")

include(polyfem_cpm_cache)

# Color output
include(UseColors)

# Extra warnings
include(Warnings)

# Sort projects inside the solution
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# Generate position independent code by default
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

################################################################################
# Polyfem library
################################################################################

# Use nanobind for Python bindings (pybind11 support removed)
include(CPM)
# Force robin-map to 1.4.1 (or >=1.3.0) BEFORE including polyfem
# This ensures CPM uses the correct version, overriding any indirect dependencies
# (e.g., polyfem's ipc-toolkit may try to use robin-map 1.2.1, which is too old)
# nanobind requires: >= 1.3.0, < 2.0.0
    CPMAddPackage(
        NAME robin-map
        GITHUB_REPOSITORY Tessil/robin-map
        GIT_TAG v1.4.1  # Use 1.4.1 (recommended) or at least >= 1.3.0, < 2.0.0
        OPTIONS
            "ROBIN_MAP_BUILD_TESTS OFF"
            "ROBIN_MAP_BUILD_EXAMPLES OFF"
    )
    if(TARGET tsl::robin_map)
        message(STATUS "Pre-declared robin-map 1.4.1 for nanobind compatibility")
    else()
        message(WARNING "Failed to pre-declare robin-map 1.4.1 - may cause version conflicts")
endif()

# dependencies
set(POLYFEM_WITH_TESTS OFF CACHE BOOL "Build PolyFEM tests")
include(polyfem)
include(polyfem_transient)

# This executable embeds schemas at build time. Only runtime binaries belong in the wheel.
if(TARGET jse_embed_spec_tool)
    set_target_properties(jse_embed_spec_tool PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tools/$<CONFIG>"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_BINARY_DIR}/tools/Release")
endif()

set(NB_STATIC_LIB OFF CACHE BOOL "Disable nanobind static library" FORCE)
include(nanobind)

# Mesh data is only needed for examples and numerical tests.
if(INPUT_POLYFEMPY_DATA_ROOT)
    include(polyfem_data)
endif()

################################################################################
# Python bindings
################################################################################

set(POLYFEMPY_SOURCES
    src/binding.cpp
    src/mesh/mesh.cpp
    src/state/state.cpp
)
source_group("Source Files" FILES ${POLYFEMPY_SOURCES})

# Place the shared runtime and the extension in the same package.
nanobind_add_module(polyfempy NB_SHARED ${POLYFEMPY_SOURCES})
if(TARGET nanobind-static)
    message(FATAL_ERROR
        "Unexpected static nanobind target.\n"
        "Keep NB_STATIC_LIB disabled and use NB_SHARED for this extension."
    )
endif()

target_include_directories(polyfempy PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(polyfempy PRIVATE polyfem::polyfem)

# nanobind supplies the ABI suffix. Keep its shared runtime next to the extension.
if(APPLE)
    set_target_properties(polyfempy PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set_target_properties(polyfempy PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

install(TARGETS polyfempy nanobind
        LIBRARY DESTINATION polyfempy COMPONENT python
        RUNTIME DESTINATION polyfempy COMPONENT python)
