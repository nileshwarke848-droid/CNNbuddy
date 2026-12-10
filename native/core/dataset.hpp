#pragma once
// ---------------------------------------------------------------------------
// CNNbuddy native core — real-dataset loader.
// Datasets are fetched and checksum-verified by native/tools/fetch_datasets.py
// (Python is the fastest language for that job: urllib, gzip, pickle, sha256).
// It normalises everything into one plain layout the C++ engine reads:
//
//   data/native/<name>/meta.json      provenance + counts + normalisation
//   data/native/<name>/train_x.bin    uint8 images, row-major N×C×H×W
//   data/native/<name>/train_y.bin    uint8 labels, N bytes
//   data/native/<name>/test_x.bin     … same for the test split
//   data/native/<name>/test_y.bin
//
// C++ only does what C++ is fastest at: reading bytes and training.
// ---------------------------------------------------------------------------
#include <string>
#include <vector>

#include "json.hpp"

namespace cnnbuddy {

struct NativeDataset {
  std::string name;          // "mnist" | "fashion" | "cifar10"
  std::string source;        // where it was fetched from
  long long classes = 0;
  long long channels = 0;
  long long imageSize = 0;
  long long trainCount = 0;
  long long testCount = 0;
  std::vector<double> mean;  // per-channel normalisation (from meta.json)
  std::vector<double> stddev;
  // raw uint8 pixels + labels for BOTH splits, loaded on demand
  std::vector<unsigned char> trainX, testX;
  std::vector<unsigned char> trainY, testY;
  bool loaded = false;
};

// Resolve the writable data root: $CNNBUDDY_DATA_DIR, else ./data walking up
// from `startDir` (the caller's cwd), else ./data.
std::string resolveDataRoot(const std::string& startDir);

// True when data/native/<name>/meta.json + all four bins are present and their
// sizes match the declared counts (cheap integrity check — the heavy sha256
// verification happened at fetch time).
bool datasetAvailable(const std::string& root, const std::string& name, std::string* whyNot = nullptr);

// Load meta + pixels into memory. Returns false with a human reason.
bool loadNativeDataset(const std::string& root, const std::string& name, NativeDataset& out, std::string& reason);

// {ok, datasets:[{id,name,available,why?,classes,imageSize,trainCount,testCount,source?}]}
Json listDatasets(const std::string& root);

} // namespace cnnbuddy
