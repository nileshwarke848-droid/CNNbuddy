#pragma once
// ---------------------------------------------------------------------------
// CNNbuddy native core — PyTorch code export ("quick offline" path).
// Mirrors the honesty rules of backend/app/export.py: branching blocks are
// refused BY NAME instead of emitting broken code; everything else becomes a
// real nn.Sequential entry with true tensor shapes in comments.
// ---------------------------------------------------------------------------
#include <string>

#include "json.hpp"

namespace cnnbuddy {

// {ok:true, code:"..."} or {ok:false, reason:"...", blocking:["resblock", ...]}
Json exportPyTorch(const Json& layers, long long inChannels, long long inputSize,
                   const std::string& datasetName);

} // namespace cnnbuddy
