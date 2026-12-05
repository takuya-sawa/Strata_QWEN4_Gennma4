option(STRATA_BUILD_GEMMA4 "Build the optional Gemma 4 26B-A4B engine from the local Gemma fork" OFF)
if(NOT STRATA_BUILD_GEMMA4)
  return()
endif()

set(STRATA_GEMMA4_GGML_DIR "" CACHE PATH "llama.cpp source matching the prebuilt CUDA ggml libraries")
set(STRATA_GEMMA4_GGML_BUILD_DIR "" CACHE PATH "Existing CUDA ggml build directory")
if(NOT EXISTS "${STRATA_GEMMA4_GGML_DIR}/ggml/include/ggml-cuda.h")
  message(FATAL_ERROR "STRATA_GEMMA4_GGML_DIR must name the source of the CUDA ggml build")
endif()

find_package(Threads REQUIRED)
add_executable(strata-gemma4 src/gemma4/g4_engine.cpp src/gemma4/g4_main.cpp)
strata_utf8_manifest(strata-gemma4)
target_include_directories(strata-gemma4 BEFORE PRIVATE "${STRATA_GEMMA4_GGML_DIR}/ggml/include")
target_link_libraries(strata-gemma4 PRIVATE strata_artifact Threads::Threads)
target_compile_definitions(strata-gemma4 PRIVATE STRATA_G4_CUDA=1)
set_target_properties(strata-gemma4 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

foreach(component ggml-cuda ggml-cpu ggml-base)
  string(REPLACE "-" "_" key "${component}")
  find_library(STRATA_GEMMA4_${key}_LIBRARY NAMES ${component}
    PATHS "${STRATA_GEMMA4_GGML_BUILD_DIR}/ggml/src/Release"
          "${STRATA_GEMMA4_GGML_BUILD_DIR}/ggml/src/${component}/Release"
          "${STRATA_GEMMA4_GGML_BUILD_DIR}/ggml/src"
          "${STRATA_GEMMA4_GGML_BUILD_DIR}/ggml/src/${component}"
          "${STRATA_GEMMA4_GGML_BUILD_DIR}/bin"
    NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(strata-gemma4 PRIVATE "${STRATA_GEMMA4_${key}_LIBRARY}")
endforeach()

if(WIN32)
  add_executable(strata-gemma4-vision src/gemma4/g4_vision.cpp)
  strata_utf8_manifest(strata-gemma4-vision)
  target_include_directories(strata-gemma4-vision PRIVATE
    "${STRATA_GEMMA4_GGML_DIR}/include"
    "${STRATA_GEMMA4_GGML_DIR}/ggml/include"
    "${STRATA_GEMMA4_GGML_DIR}/tools/mtmd")
  target_compile_definitions(strata-gemma4-vision PRIVATE LLAMA_SHARED GGML_SHARED)
  set_target_properties(strata-gemma4-vision PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/gemma4-vision")

  find_library(STRATA_GEMMA4_LLAMA_LIBRARY NAMES llama
    PATHS "${STRATA_GEMMA4_GGML_BUILD_DIR}/src/Release" "${STRATA_GEMMA4_GGML_BUILD_DIR}/src"
    NO_DEFAULT_PATH REQUIRED)
  find_library(STRATA_GEMMA4_MTMD_LIBRARY NAMES mtmd
    PATHS "${STRATA_GEMMA4_GGML_BUILD_DIR}/tools/mtmd/Release" "${STRATA_GEMMA4_GGML_BUILD_DIR}/tools/mtmd"
    NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(strata-gemma4-vision PRIVATE
    "${STRATA_GEMMA4_MTMD_LIBRARY}" "${STRATA_GEMMA4_LLAMA_LIBRARY}" "${STRATA_GEMMA4_ggml_base_LIBRARY}")

  foreach(component ggml-base ggml-cpu ggml-cuda ggml llama mtmd)
    find_file(STRATA_GEMMA4_VISION_${component}_DLL NAMES "${component}.dll"
      PATHS "${STRATA_GEMMA4_GGML_BUILD_DIR}/bin/Release" "${STRATA_GEMMA4_GGML_BUILD_DIR}/bin"
      NO_DEFAULT_PATH REQUIRED)
    add_custom_command(TARGET strata-gemma4-vision POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${STRATA_GEMMA4_VISION_${component}_DLL}" "$<TARGET_FILE_DIR:strata-gemma4-vision>" VERBATIM)
  endforeach()
endif()

if(WIN32)
  foreach(component ggml-cuda ggml-cpu ggml-base ggml)
    find_file(STRATA_GEMMA4_${component}_DLL NAMES "${component}.dll"
      PATHS "${STRATA_GEMMA4_GGML_BUILD_DIR}/bin/Release" "${STRATA_GEMMA4_GGML_BUILD_DIR}/bin"
      NO_DEFAULT_PATH REQUIRED)
    add_custom_command(TARGET strata-gemma4 POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${STRATA_GEMMA4_${component}_DLL}" "$<TARGET_FILE_DIR:strata-gemma4>" VERBATIM)
  endforeach()
endif()
