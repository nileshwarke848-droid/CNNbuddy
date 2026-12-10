#pragma once
// ---------------------------------------------------------------------------
// CNNbuddy native core — local trainer.
// A small, honest CPU trainer for the window build: it really runs forward,
// backward and SGD on a deterministic synthetic dataset that ships in the
// binary (no downloads). It is NOT the full PyTorch backend — layers the
// native trainer does not implement are reported by name instead of being
// silently skipped. See docs/NATIVE_ARCHITECTURE.md for the support table.
// ---------------------------------------------------------------------------
#include <functional>
#include <string>
#include <vector>

#include "json.hpp"

namespace cnnbuddy {

struct TrainOptions {
  long long epochs = 5;
  long long samples = 360;  // training samples generated per run
  long long batch = 32;
  double lr = 0.01;
  long long seed = 42;
};

// Diagnose a layer list for trainability without training (names blockers).
// Returns {"ok":true} or {"ok":false,"unsupported":[...],"reason":"..."}.
Json diagnoseTrainability(const Json& layers, long long inChannels, long long inputSize);

// Progress sink — one human-readable line per epoch (window log / CLI stream).
using TrainLog = std::function<void(const std::string&)>;

// Train. `req` = {layers, dataset?: "synthetic"|"mnist"|"fashion"|"cifar10",
//                 meta:{in_channels,input_size} (synthetic only),
//                 epochs?, samples?, batch?, lr?, seed?, dataDir?, stream?}
// Real datasets must be fetched first (native/tools/fetch_datasets.py);
// without `dataset` the run uses the built-in synthetic shapes (legacy path).
// Response: {ok, history:[{epoch,loss,acc,valLoss,valAcc}], params, seconds, note}
// or {ok:false, reason} — never throws. `log` may be null.
Json trainModel(const Json& req, TrainLog log = nullptr);

// Deterministic synthetic dataset ("shapes-v1": circle / cross / square).
// Exposed for tests. x is N×C×H×W in [0,1]; y holds class ids 0..2.
struct SynthData {
  std::vector<float> x;   // N×C×H×W, normalised floats
  std::vector<int> y;
  int n = 0, c = 1, h = 28, w = 28;
  int classes = 3;        // 3 for synthetic, dataset classes for real data
};
SynthData makeSynthData(int n, int c, int h, int w, long long seed);

} // namespace cnnbuddy
