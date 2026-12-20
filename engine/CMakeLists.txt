cmake_minimum_required(VERSION 3.16)
project(echobridge_engine CXX)

# EchoBridge's real-time engine: one process, one CUDA context, built on the
# self-maintained llama.cpp fork (https://github.com/flufy3d/llama.cpp).
# The fork is built in its own tree (WSL native filesystem); this project links
# its shared libraries, so a fork change is rebuilt once, in the fork:
#
#   cmake -S engine -B ~/build/echobridge -G Ninja -DCMAKE_BUILD_TYPE=Release \
#         -DLLAMA_CPP_DIR=$HOME/src/llama.cpp -DLLAMA_CPP_BUILD_DIR=$HOME/build/fork-snap
#   cmake --build ~/build/echobridge
#
# (fork-snap is a snapshot of the fork's bin/; ~/src/llama.cpp/build works the same way.)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_CPP_DIR "$ENV{HOME}/src/llama.cpp" CACHE PATH "llama.cpp fork source tree")
set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build" CACHE PATH "llama.cpp fork build tree")

set(LLAMA_LIB_DIR "${LLAMA_CPP_BUILD_DIR}/bin")
# find_library caches its result: re-resolve when LLAMA_CPP_BUILD_DIR changes in an existing build tree,
# or the link keeps the old tree's libraries while the rpath points at the new one
# ggml-cpu: the CPU backend API (ggml_backend_cpu_init, ggml_backend_cpu_set_n_threads, ggml_graph_compute)
# is exported only by libggml-cpu.so.  Nothing in engine/ calls it today: the gateway's Silero VAD
# (vad.cpp) was moved off the ggml graph to plain float64 C++ loops (vad review R3), so the entry is kept
# only for a future CPU-backend user.  libggml.so already has it as NEEDED, so this adds no library at run
# time; with --as-needed a binary that does not call it gets no NEEDED entry for it.
set(EB_FORK_LIBS llama mtmd ggml ggml-base ggml-cpu)
if(NOT "${EB_LIB_DIR_RESOLVED}" STREQUAL "${LLAMA_LIB_DIR}")
    foreach(lib ${EB_FORK_LIBS})
        unset(EB_LIB_${lib} CACHE)
    endforeach()
    set(EB_LIB_DIR_RESOLVED "${LLAMA_LIB_DIR}" CACHE INTERNAL "directory the EB_LIB_* paths came from")
endif()
foreach(lib ${EB_FORK_LIBS})
    find_library(EB_LIB_${lib} NAMES ${lib} PATHS "${LLAMA_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
endforeach()

add_library(llama_fork INTERFACE)
target_include_directories(llama_fork INTERFACE
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/tools/mtmd")
# the fork's vendored header-only libraries (nlohmann/json)
target_include_directories(llama_fork SYSTEM INTERFACE "${LLAMA_CPP_DIR}/vendor")
target_link_libraries(llama_fork INTERFACE
    ${EB_LIB_mtmd} ${EB_LIB_llama} ${EB_LIB_ggml} ${EB_LIB_ggml-cpu} ${EB_LIB_ggml-base})

set(CMAKE_BUILD_RPATH "${LLAMA_LIB_DIR}")
set(CMAKE_INSTALL_RPATH "${LLAMA_LIB_DIR}")

if(NOT MSVC)
    add_compile_options(-Wall -Wextra -Wno-unused-parameter)
endif()

add_library(echobridge_core STATIC
    src/common.cpp
    src/asr.cpp
    src/asr_stream.cpp
    src/asr_text.cpp
    src/tts.cpp
    src/wav.cpp)
target_include_directories(echobridge_core PUBLIC src)
target_link_libraries(echobridge_core PUBLIC llama_fork)

add_executable(echobridge-tts-bench tools/tts_bench.cpp)
target_link_libraries(echobridge-tts-bench PRIVATE echobridge_core)

add_executable(echobridge-asr-bench tools/asr_bench.cpp)
target_link_libraries(echobridge-asr-bench PRIVATE echobridge_core)

# ---- the C++ gateway (PHASE9 phase 3 plan §3.1) ----------------------------------------------------
# One server executable plus a test-only tool, both on the static echobridge_gateway library.  HTTP, WS
# and the LLM client use the fork's vendored cpp-httplib 0.69.0, compiled here with TLS through system
# OpenSSL (required: one build, one client path).  The fork's libcpp-httplib.a and libllama-common
# (httplib built without SSL) are never linked, so the SSL-enabled copy has no ODR clash (R1 b).
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)

set(EB_HTTPLIB_CPP "${LLAMA_CPP_DIR}/vendor/cpp-httplib/httplib.cpp")
# vendored code: its warnings only are silenced (our sources keep -Wall -Wextra; httplib.h and
# nlohmann/json.hpp come through the SYSTEM include of ${LLAMA_CPP_DIR}/vendor)
set_source_files_properties("${EB_HTTPLIB_CPP}" PROPERTIES COMPILE_OPTIONS "-w")

add_library(echobridge_gateway STATIC
    src/config.cpp
    src/voices.cpp
    src/text.cpp
    src/vad.cpp
    src/llm.cpp
    src/speech.cpp
    src/session.cpp
    src/preempt.cpp
    "${EB_HTTPLIB_CPP}")
# PUBLIC: httplib.h's class layout depends on it, so every user of the header must agree with httplib.cpp
target_compile_definitions(echobridge_gateway PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
target_link_libraries(echobridge_gateway PUBLIC echobridge_core OpenSSL::SSL OpenSSL::Crypto Threads::Threads)

add_executable(echobridge-server src/server.cpp)
target_link_libraries(echobridge-server PRIVATE echobridge_gateway)

# test-only (plan §3.1, Appendix A row 15): --selftest, --vad-dump, --vad-events, --llm-check,
# --speech-check, --voices-check, --json-check, --dedup-replay, --preempt-eval, --preempt-bench (Phase 4);
# never shipped, never started by the black-box harness
add_executable(echobridge-gateway-tool
    tools/gateway_tool.cpp
    tools/gw_text.cpp
    tools/gw_vad.cpp
    tools/gw_voices.cpp
    tools/gw_llm.cpp
    tools/gw_speech.cpp
    tools/gw_preempt.cpp)
target_include_directories(echobridge-gateway-tool PRIVATE tools)
target_link_libraries(echobridge-gateway-tool PRIVATE echobridge_gateway)
