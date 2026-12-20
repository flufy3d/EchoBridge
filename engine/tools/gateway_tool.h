#pragma once

// echobridge-gateway-tool: the test-only executable of the C++ gateway (phase 3 plan §3.1, §6.1, §6.2;
// Appendix A row 15).  Not shipped, never started by the black-box harness.  Same pattern as
// echobridge-asr-bench --selftest.
//
//   --selftest FILE [FILE...]   §6.1: JSON {"groups": {"<name>": [case, ...], ...}} (other top-level keys
//                               are ignored).  Every group goes to the module that claims its name:
//                               text groups -> gw_text, registry/config groups -> gw_voices; a name no
//                               module claims is an error.  Exit 0 iff every group is claimed, at least
//                               one case ran and no case mismatched.
//   --vad-dump ...              §6.2 V1   (gw_vad)
//   --vad-events ...            §6.2 V2, --dump-dir for the 3-fixture checks (§9 steps 4, 6)   (gw_vad)
//   --llm-check MODE ...        (gw_llm)
//   --speech-check MODE ...     (gw_speech)
//   --voices-check MODE ...     (gw_voices)
//   --json-check ...            parse_frame vs Json::parse, nesting limit, wide-object timing   (gw_text)
//
// The flag sets of each mode are documented in var/bench/phase9/phase3_interfaces.md and in each
// gw_<module>.cpp's usage text.
//
// Owner: the scaffold (this header and gateway_tool.cpp are frozen).  Each gw_<module>.cpp is owned by
// its module agent and implements its entry points below.  A module's tool code may call only its own
// module, echobridge_core (engine/src/{asr,asr_stream,asr_text,tts,wav,common}), the vendored libraries
// and inline/data parts of other headers: another module's .cpp is a stub in that agent's copy.

#include <nlohmann/json.hpp>

#include <string>

namespace eb {
namespace gwtool {

using Json = nlohmann::ordered_json;

// One --selftest group's outcome.
struct GroupResult {
    bool claimed = false;            // false: this module does not own the group name
    int cases = 0;                   // cases run
    int mismatches = 0;
    Json failures = Json::array();   // up to 20 mismatching cases, e.g. {"id", "in", "want", "got"}
    Json info = Json::object();      // optional extra summary (printed)
};

// --selftest: called once per group, in file order.  `cases` is the group's JSON array as written by the
// module's generator (scripts/gateway_text_cases.py, scripts/gateway_voices_cases.py).  Must not throw
// for a claimed group: a malformed case counts as a mismatch.  Thread: main.
GroupResult text_selftest_group(const std::string & group, const Json & cases);    // gw_text.cpp
GroupResult voices_selftest_group(const std::string & group, const Json & cases);  // gw_voices.cpp

// Mode entry points.  argv[0] is the mode flag itself ("--vad-dump", "--vad-events", "--llm-check", ...),
// argv[1..argc-1] its arguments.  Return the process exit code: 0 pass, 1 check failed, 2 usage error.
int vad_main(int argc, char ** argv);     // gw_vad.cpp: --vad-dump, --vad-events
int llm_main(int argc, char ** argv);     // gw_llm.cpp: --llm-check
int speech_main(int argc, char ** argv);  // gw_speech.cpp: --speech-check
int voices_main(int argc, char ** argv);  // gw_voices.cpp: --voices-check
int text_json_main(int argc, char ** argv);  // gw_text.cpp: --json-check (review R1/R2: text.h parse_frame)

}  // namespace gwtool
}  // namespace eb
