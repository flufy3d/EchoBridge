// echobridge-gateway-tool: the dispatcher (phase 3 plan §3.1).  Routes each mode to its module's entry
// point (gateway_tool.h); --selftest reads the case files and hands every group to the module that
// claims it.  Owner: the scaffold (frozen).

#include "gateway_tool.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using eb::gwtool::GroupResult;
using eb::gwtool::Json;

std::string dump(const Json & j) {
    return j.dump(-1, ' ', false, Json::error_handler_t::replace);
}

void usage() {
    fprintf(stderr,
        "usage: echobridge-gateway-tool MODE ...\n"
        "  --selftest FILE [FILE...]     selftest groups (JSON {\"groups\": {name: [cases]}}); text groups -> gw_text,\n"
        "                                registry/config groups -> gw_voices; an unclaimed group is an error\n"
        "  --vad-dump WAV [...]          per-window Silero probabilities (V1)\n"
        "  --vad-events WAV [...]        segmentation events (V2; --dump-dir for the fixture checks)\n"
        "  --llm-check MODE [...]        LLM client checks (body, sse, chat, warm, abort)\n"
        "  --speech-check MODE [...]     pacer / TTS worker checks\n"
        "  --voices-check MODE [...]     registry / config / voice codes checks\n"
        "  --json-check [...]            client frame parser (text.h parse_frame) checks\n"
        "  --dedup-replay [...]          PhraseDedup replay of recorded --llm-check chat streams\n"
        "  --preempt-eval [...]          pre-emptive phrase dump / parity, --prompt-check, --outcome-check\n"
        "  --preempt-bench [...]         pre-emptive phrase timing (idle / TTS / ASR load), cancel latency, vram_mb\n"
        "  --memory-check MODE [...]     MemKernel GPU priority isolation & TTS contention checks\n"
        "  MODE --help                   the mode's own flags\n");
}

// one file's groups through the modules; returns false on a fatal error (unreadable file, bad JSON,
// an unclaimed group)
bool run_selftest_file(const std::string & path, Json & summary_groups, int & total, int & bad) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "selftest: cannot open %s\n", path.c_str());
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    Json doc;
    try {
        doc = Json::parse(ss.str());
    } catch (const std::exception & e) {
        fprintf(stderr, "selftest: %s is not JSON: %s\n", path.c_str(), e.what());
        return false;
    }
    if (!doc.is_object() || !doc.contains("groups") || !doc["groups"].is_object()) {
        fprintf(stderr, "selftest: %s has no \"groups\" object\n", path.c_str());
        return false;
    }
    bool ok = true;
    for (const auto & [name, cases] : doc["groups"].items()) {
        if (!cases.is_array()) {
            fprintf(stderr, "selftest: %s group %s is not an array\n", path.c_str(), name.c_str());
            ok = false;
            continue;
        }
        GroupResult r;
        const char * module = "text";
        try {
            r = eb::gwtool::text_selftest_group(name, cases);
            if (!r.claimed) {
                module = "voices";
                r = eb::gwtool::voices_selftest_group(name, cases);
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "selftest: group %s threw: %s\n", name.c_str(), e.what());
            r.claimed = true;
            r.cases = (int) cases.size();
            r.mismatches = (int) cases.size();
        }
        if (!r.claimed) {
            printf("FAIL %s: no module claims this group\n", name.c_str());
            fflush(stdout);
            ok = false;
            continue;
        }
        total += r.cases;
        bad += r.mismatches;
        Json & g = summary_groups[name];
        g["module"] = module;
        g["cases"] = g.value("cases", 0) + r.cases;
        g["mismatches"] = g.value("mismatches", 0) + r.mismatches;
        printf("%s %s (%s) cases=%d mismatches=%d%s%s\n", r.mismatches == 0 && r.cases > 0 ? "ok  " : "FAIL",
               name.c_str(), module, r.cases, r.mismatches, r.info.empty() ? "" : " ",
               r.info.empty() ? "" : dump(r.info).c_str());
        for (const auto & fl : r.failures) {
            printf("  %s\n", dump(fl).c_str());
        }
        if (r.cases == 0) {
            ok = false;  // an empty group checks nothing
        }
        fflush(stdout);
    }
    return ok;
}

int selftest(int argc, char ** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    Json groups = Json::object(), files = Json::array();
    int total = 0, bad = 0;
    bool ok = true;
    for (int i = 1; i < argc; i++) {
        files.push_back(argv[i]);
        ok = run_selftest_file(argv[i], groups, total, bad) && ok;
    }
    printf("%s\n", dump({{"selftest", files}, {"cases", total}, {"mismatches", bad}, {"groups", groups}}).c_str());
    return ok && bad == 0 && total > 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2 || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) {
        usage();
        return argc < 2 ? 2 : 0;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "--selftest") {
            return selftest(argc - 1, argv + 1);
        }
        if (mode == "--vad-dump" || mode == "--vad-events") {
            return eb::gwtool::vad_main(argc - 1, argv + 1);
        }
        if (mode == "--llm-check") {
            return eb::gwtool::llm_main(argc - 1, argv + 1);
        }
        if (mode == "--speech-check") {
            return eb::gwtool::speech_main(argc - 1, argv + 1);
        }
        if (mode == "--voices-check") {
            return eb::gwtool::voices_main(argc - 1, argv + 1);
        }
        if (mode == "--json-check") {
            return eb::gwtool::text_json_main(argc - 1, argv + 1);
        }
        if (mode == "--dedup-replay") {
            return eb::gwtool::dedup_replay_main(argc - 1, argv + 1);
        }
        if (mode == "--preempt-eval" || mode == "--preempt-bench") {
            return eb::gwtool::preempt_main(argc - 1, argv + 1);
        }
        if (mode == "--memory-check") {
            return eb::gwtool::memory_main(argc - 1, argv + 1);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "%s: %s\n", mode.c_str(), e.what());
        return 1;
    }
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    usage();
    return 2;
}
