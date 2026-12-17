// Windows power throttling. Windows 11 rates every process by the window it belongs to (in focus,
// visible, minimized or covered; a process without a window by the window of the process that
// started it) and runs processes it rates as background work on the efficiency cores at a low
// clock: a production run started by a background process while the machine was not in use took
// 30 instead of 6 ms per step on 8 threads. disable_power_throttling() asks Windows to run this
// process at full speed wherever it was started from (SetProcessInformation, ProcessPowerThrottling:
// execution-speed throttling under the program's control and switched off). It changes nothing
// in the results.
#pragma once

#include <string>

namespace ff {

// Call first in main(). Returns "off" on success, "default (...)" with the Windows error code when
// the call failed, and "" on other systems, where there is nothing to switch off.
std::string disable_power_throttling();

}  // namespace ff
