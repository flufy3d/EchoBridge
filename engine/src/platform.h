#pragma once

// Minimal cross-platform OS helpers for Linux (POSIX) and native Windows (_WIN32).
// Header-only so every engine module and tool can include it without extra build targets.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <io.h>
#include <process.h>
#include <psapi.h>
#include <sys/stat.h>
#else
#include <cerrno>
#include <pwd.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace eb {

inline void current_time_ms(std::time_t & sec, int & ms) {
    const auto now = std::chrono::system_clock::now();
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    sec = (std::time_t) (total_ms / 1000);
    ms = (int) (total_ms % 1000);
    if (ms < 0) {
        ms += 1000;
        sec -= 1;
    }
}

inline void local_time(std::time_t t, struct tm * out) {
#ifdef _WIN32
    localtime_s(out, &t);
#else
    localtime_r(&t, out);
#endif
}

inline int current_pid() {
#ifdef _WIN32
    return _getpid();
#else
    return (int) getpid();
#endif
}

// Resident set size in MiB, rounded to 0.1 MiB (matches app.py / /healthz / /metrics).
inline double process_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return std::round(((double) pmc.WorkingSetSize / (1024.0 * 1024.0)) * 10.0) / 10.0;
    }
    return 0.0;
#else
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) {
        return 0.0;
    }
    char line[256];
    double mb = 0.0;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            mb = std::round(((double) strtol(line + 6, nullptr, 10) / 1024.0) * 10.0) / 10.0;
            break;
        }
    }
    fclose(f);
    return mb;
#endif
}

inline void ignore_sigpipe() {
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif
}

inline void set_env_var(const char * name, const char * value, bool overwrite) {
#ifdef _WIN32
    if (!overwrite && getenv(name) != nullptr) {
        return;
    }
    _putenv_s(name, value ? value : "");
#else
    setenv(name, value ? value : "", overwrite ? 1 : 0);
#endif
}

inline void unset_env_var(const char * name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

inline bool platform_is_regular_file(const std::string & path) {
#ifdef _WIN32
    struct _stat64 sb;
    return _stat64(path.c_str(), &sb) == 0 && ((sb.st_mode & _S_IFMT) == _S_IFREG);
#else
    struct stat sb;
    return stat(path.c_str(), &sb) == 0 && S_ISREG(sb.st_mode);
#endif
}

inline bool platform_file_exists(const std::string & path) {
#ifdef _WIN32
    struct _stat64 sb;
    return _stat64(path.c_str(), &sb) == 0;
#else
    struct stat sb;
    return stat(path.c_str(), &sb) == 0;
#endif
}

inline bool platform_is_dir(const std::string & path) {
#ifdef _WIN32
    struct _stat64 sb;
    return _stat64(path.c_str(), &sb) == 0 && ((sb.st_mode & _S_IFMT) == _S_IFDIR);
#else
    struct stat sb;
    return stat(path.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode);
#endif
}

inline int platform_mkdir(const std::string & path) {
#ifdef _WIN32
    return _mkdir(path.c_str());
#else
    return mkdir(path.c_str(), 0755);
#endif
}

inline void platform_unlink(const std::string & path) {
#ifdef _WIN32
    _unlink(path.c_str());
#else
    unlink(path.c_str());
#endif
}

inline bool platform_replace_file(const std::string & tmp, const std::string & dst) {
#ifdef _WIN32
    return MoveFileExA(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return rename(tmp.c_str(), dst.c_str()) == 0;
#endif
}

[[noreturn]] inline void platform_quick_exit(int code) {
    fflush(nullptr);
    std::_Exit(code);
}

}  // namespace eb
