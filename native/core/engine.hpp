#pragma once
// ---------------------------------------------------------------------------
// CNNbuddy native core — engine front door.
// One JSON request in, one JSON response out:
//   {op:"version"|"simulate"|"simulate-cases"|"presets"|"check"|"train"|"export", ...}
// Never throws: failures come back as {ok:false, reason:"..."}.
// ---------------------------------------------------------------------------
#include "json.hpp"
#include "trainer.hpp"

namespace cnnbuddy {

// `log` receives progress lines during "train" (window log / CLI streaming).
Json runEngine(const Json& req, TrainLog log = nullptr);

} // namespace cnnbuddy
