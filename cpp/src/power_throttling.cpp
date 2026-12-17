// MinGW-w64 targets Windows 7 by default, which hides SetProcessInformation (Windows 8 and later)
#if defined(__MINGW32__) && (!defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0602)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif

#include "power_throttling.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ff {

std::string disable_power_throttling() {
#ifdef _WIN32
    PROCESS_POWER_THROTTLING_STATE state = {};
    state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;  // the program sets the execution speed
    state.StateMask = 0;                                           // and does not want it throttled
    if (SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, static_cast<DWORD>(sizeof(state))))
        return "off";
    return "default (SetProcessInformation failed, error " + std::to_string(GetLastError()) + ")";
#else
    return "";
#endif
}

}  // namespace ff
