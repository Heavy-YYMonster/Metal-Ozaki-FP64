#ifndef OZAKI_SOLVER_SETTINGS_H
#define OZAKI_SOLVER_SETTINGS_H

#include <optional>

// Tests force a panel decision on the calling thread. Other calls keep the
// production policy, including the full-precision fallback.
struct PanelSettings {
    std::optional<bool> fp32, inverse;
    std::optional<double> condition;
    static thread_local PanelSettings *current;
    PanelSettings *previous = current;

    PanelSettings() { current = this; }
    ~PanelSettings() { current = previous; }
    PanelSettings(const PanelSettings &) = delete;
    PanelSettings &operator=(const PanelSettings &) = delete;
};

#endif
