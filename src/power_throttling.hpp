// Windows slows down a process it rates as background work, e.g. one started by another program whose
// window is in the background. Long runs opt out to keep full speed.
#pragma once

#include <string>

// "off" when the opt-out took effect, the reason when it failed, "" on other systems.
std::string disable_power_throttling();
