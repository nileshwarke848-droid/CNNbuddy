#pragma once
// ---------------------------------------------------------------------------
// CNNbuddy native core — tensor-shape simulator.
// This is a deliberate third implementation of the same contract as
//   backend/app/shapes.py        (Python — drives training/exports)
//   frontend/src/lib/simulate.ts (TypeScript — runs in the browser)
// scripts/check_simulators.py compares all three case by case. Do not "fix"
// behaviour here without fixing the other two: parity is the feature.
// ---------------------------------------------------------------------------
#include <string>
#include <vector>

#include "json.hpp"

namespace cnnbuddy {

struct ShapeStep {
  long long spatial = 0;
  long long channels = 0;
  long long flat = -1; // -1 == None in the Python implementation
  bool ok = true;
  std::string problem; // set when a layer reports an impossible shape
};

// simulate_shapes() port: returns the records array (index/type/label/inShape/outShape).
Json simulateShapes(const Json& layers, long long inChannels, long long inputSize);

// Numeric walk used by the trainer + parameter counter (same state machine,
// without the display strings). Returns false on an impossible chain.
bool walkDims(const Json& layers, long long inChannels, long long inputSize,
              std::vector<ShapeStep>& steps, std::string& problem);

// final_linear_size() port — the flat width a Dense layer finally sees.
long long finalLinearSize(const Json& layers, long long inChannels, long long inputSize);

// Trainable-parameter estimate: exact for the sequential subset (conv / dense /
// norm / attention-free stacks), a documented estimate for branching blocks.
long long estimateParams(const Json& layers, long long inChannels, long long inputSize);

// Dataset meta lookup, mirroring shared/dataset_meta.json (single source of
// truth in the repo; the values below are read from that file by the build
// step only if present — kept inline so the core stays dependency-free).
struct DatasetMeta {
  long long inChannels = 1;
  long long inputSize = 28;
  long long numClasses = 10;
};
DatasetMeta datasetMeta(const std::string& name); // "mnist" | "fashion" | "cifar10"

} // namespace cnnbuddy
