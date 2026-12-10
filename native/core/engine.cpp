// CNNbuddy native core — engine dispatch.
#include "engine.hpp"

#include "dataset.hpp"
#include "export_py.hpp"
#include "shapes.hpp"
#include "trainer.hpp"

namespace cnnbuddy {
namespace {

// Built-in presets — the same models as frontend/src/lib/tools.ts
// PRESET_MODELS (curated subset for the native window; ids match).
const char* PRESETS_JSON = R"json([
 {"id":"starter_cnn","name":"Starter CNN","icon":"🌱",
  "tagline":"The classic two-block digits learner — great first train",
  "layers":[
    {"type":"conv2d","label":"Conv2D","params":{"filters":32,"kernel":3,"stride":1,"padding":1}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"flatten","label":"Flatten","params":{}},
    {"type":"dense","label":"Dense","params":{"units":128}},
    {"type":"dropout","label":"Dropout","params":{"rate":0.3}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"tiny_fast","name":"Tiny & Fast","icon":"🐇",
  "tagline":"Minimal model for smoke tests and weak machines",
  "layers":[
    {"type":"conv2d","label":"Conv2D","params":{"filters":16,"kernel":3,"stride":1,"padding":1}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"flatten","label":"Flatten","params":{}},
    {"type":"dense","label":"Dense","params":{"units":64}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"mlp_classic","name":"Classic MLP","icon":"🔗",
  "tagline":"No convolutions at all — a strong baseline for digits",
  "layers":[
    {"type":"flatten","label":"Flatten","params":{}},
    {"type":"dense","label":"Dense","params":{"units":256}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"dense","label":"Dense","params":{"units":128}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"dropout","label":"Dropout","params":{"rate":0.3}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"double_conv_stack","name":"Double Trouble","icon":"🏗️",
  "tagline":"Two double-conv stages — rich features, still CPU-friendly",
  "layers":[
    {"type":"conv2d","label":"Conv2D","params":{"filters":32,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":32,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"flatten","label":"Flatten","params":{}},
    {"type":"dense","label":"Dense","params":{"units":128}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"deep_cnn","name":"Deep Dive","icon":"🌊",
  "tagline":"Three downscaling stages — needs patience, rewards it",
  "layers":[
    {"type":"conv2d","label":"Conv2D","params":{"filters":32,"kernel":3,"stride":1,"padding":1}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":128,"kernel":3,"stride":1,"padding":1}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"flatten","label":"Flatten","params":{}},
    {"type":"dense","label":"Dense","params":{"units":256}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"vgg_ish","name":"VGG-ish Block","icon":"🏛️",
  "tagline":"Double convs per scale, VGG16 flavour",
  "layers":[
    {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":128,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":128,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"flatten","label":"Flatten","params":{}},
    {"type":"dense","label":"Dense","params":{"units":256}},
    {"type":"dropout","label":"Dropout","params":{"rate":0.4}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"photo_gap","name":"Photo-Ready (GAP)","icon":"🌐",
  "tagline":"Global Average Pooling instead of Flatten — stays parameter-lean",
  "layers":[
    {"type":"conv2d","label":"Conv2D","params":{"filters":32,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":128,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"gap","label":"Global Avg Pool","params":{}},
    {"type":"dropout","label":"Dropout","params":{"rate":0.3}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"resnet_mini","name":"ResNet Mini","icon":"🧬",
  "tagline":"Residual blocks with skip connections — CPU-friendly",
  "layers":[
    {"type":"conv2d","label":"Conv2D","params":{"filters":16,"kernel":3,"stride":1,"padding":1}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"resblock","label":"Residual Block","params":{"filters":32,"stride":1}},
    {"type":"resblock","label":"Residual Block","params":{"filters":64,"stride":2}},
    {"type":"flatten","label":"Flatten","params":{}},
    {"type":"dense","label":"Dense","params":{"units":128}},
    {"type":"dropout","label":"Dropout","params":{"rate":0.3}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"mobilenet_v2","name":"MobileNetV2 Mini","icon":"🔁",
  "tagline":"Inverted residual blocks — phone-fast, far fewer parameters",
  "layers":[
    {"type":"conv2d","label":"Pointwise 1×1","params":{"filters":16,"kernel":1,"stride":1,"padding":0}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"invertedresidual","label":"Inverted Residual","params":{"filters":16,"stride":1,"expand":4}},
    {"type":"invertedresidual","label":"Inverted Residual","params":{"filters":32,"stride":2,"expand":4}},
    {"type":"invertedresidual","label":"Inverted Residual","params":{"filters":64,"stride":2,"expand":4}},
    {"type":"gap","label":"Global Avg Pool","params":{}},
    {"type":"dense","label":"Dense","params":{"units":10}}]},
 {"id":"bn_heavy","name":"BN-Heavy Stabilizer","icon":"📏",
  "tagline":"BatchNorm everywhere — when training feels unstable",
  "layers":[
    {"type":"conv2d","label":"Conv2D","params":{"filters":32,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
    {"type":"flatten","label":"Flatten","params":{}},
    {"type":"dense","label":"Dense","params":{"units":128}},
    {"type":"batchnorm","label":"BatchNorm","params":{}},
    {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
    {"type":"dense","label":"Dense","params":{"units":10}}]}
])json";

Json okObj() { Json r = Json::makeObj(); r.set("ok", Json::of(true)); return r; }
Json failObj(const std::string& why) {
  Json r = Json::makeObj();
  r.set("ok", Json::of(false));
  r.set("reason", Json::of(why));
  return r;
}

void resolveMeta(const Json& req, long long& inC, long long& inS, std::string& dsName) {
  inC = 1; inS = 28;
  dsName = req.str("dataset");
  if (const Json* meta = req.find("meta")) {
    inC = meta->pyInt("in_channels", 1);
    inS = meta->pyInt("input_size", 28);
    if (dsName.empty()) dsName = "custom input";
  } else if (!dsName.empty()) {
    DatasetMeta m = datasetMeta(dsName);
    inC = m.inChannels;
    inS = m.inputSize;
  } else {
    dsName = "mnist-style input";
  }
}

const Json& presetsArray() {
  static const Json presets = Json::parse(PRESETS_JSON);
  return presets;
}

} // namespace

Json runEngine(const Json& req, TrainLog log) {
  try {
    const std::string op = req.str("op");
    if (op == "version") {
      Json r = okObj();
      r.set("name", Json::of("cnnbuddy-native"));
      r.set("core", Json::of("0.1.0"));
      r.set("cpp", Json::of(__VERSION__));
      return r;
    }
    if (op == "simulate" || op == "simulate-cases") {
      if (op == "simulate-cases") {
        // Parity harness payload: {cases:[{layers, meta:{in_channels,input_size}}]}
        Json out = Json::makeArr();
        const Json* cases = req.find("cases");
        if (!cases || !cases->isArr()) return failObj("simulate-cases needs a \"cases\" array");
        for (size_t i = 0; i < cases->size(); ++i) {
          const Json& c = cases->at(i);
          long long inC = 1, inS = 28;
          if (const Json* meta = c.find("meta")) {
            inC = meta->pyInt("in_channels", 1);
            inS = meta->pyInt("input_size", 28);
          }
          const Json* layers = c.find("layers");
          static const Json emptyArr = Json::makeArr();
          out.push(simulateShapes(layers ? *layers : emptyArr, inC, inS));
        }
        return out; // the harness compares the bare array
      }
      const Json* layers = req.find("layers");
      if (!layers) return failObj("simulate needs a \"layers\" array");
      long long inC = 1, inS = 28;
      std::string ds;
      resolveMeta(req, inC, inS, ds);
      Json r = okObj();
      r.set("records", simulateShapes(*layers, inC, inS));
      return r;
    }
    if (op == "presets") {
      Json r = okObj();
      Json arr = Json::makeArr();
      const Json& presets = presetsArray();
      for (size_t i = 0; i < presets.size(); ++i) {
        const Json& p = presets.at(i);
        Json entry = Json::makeObj();
        entry.set("id", Json::of(p.str("id")));
        entry.set("name", Json::of(p.str("name")));
        entry.set("tagline", Json::of(p.str("tagline")));
        entry.set("icon", Json::of(p.str("icon")));
        const Json* layers = p.find("layers");
        if (layers) entry.set("layers", *layers);
        Json diag = diagnoseTrainability(layers ? *layers : Json::makeArr(), 1, 28);
        entry.set("trains", Json::of(diag.getBool("ok")));
        if (!diag.getBool("ok")) {
          if (const Json* w = diag.find("why")) entry.set("why", *w);
          if (const Json* u = diag.find("unsupported"); u && u->size() > 0)
            entry.set("unsupported", *u);
        }
        Json exp = exportPyTorch(layers ? *layers : Json::makeArr(), 1, 28, "mnist-style input");
        entry.set("exports", Json::of(exp.getBool("ok")));
        if (!exp.getBool("ok") && exp.has("reason")) entry.set("exportWhy", *exp.find("reason"));
        entry.set("params", Json::of(estimateParams(layers ? *layers : Json::makeArr(), 1, 28)));
        arr.push(std::move(entry));
      }
      r.set("presets", std::move(arr));
      return r;
    }
    if (op == "check") {
      const Json* layers = req.find("layers");
      if (!layers || !layers->isArr()) return failObj("check needs a \"layers\" array");
      long long inC = 1, inS = 28;
      std::string ds;
      resolveMeta(req, inC, inS, ds);
      Json r = okObj();
      std::vector<ShapeStep> steps;
      std::string problem;
      const bool shapesOk = walkDims(*layers, inC, inS, steps, problem);
      r.set("builds", Json::of(shapesOk));
      if (!shapesOk) r.set("problem", Json::of(problem));
      r.set("records", simulateShapes(*layers, inC, inS));
      r.set("params", Json::of(estimateParams(*layers, inC, inS)));
      Json diag = diagnoseTrainability(*layers, inC, inS);
      Json trainInfo = Json::makeObj();
      trainInfo.set("trains", Json::of(diag.getBool("ok")));
      if (const Json* u = diag.find("unsupported")) trainInfo.set("unsupported", *u);
      if (const Json* w = diag.find("why")) trainInfo.set("why", *w);
      r.set("trainability", std::move(trainInfo));
      Json exp = exportPyTorch(*layers, inC, inS, ds);
      r.set("exports", Json::of(exp.getBool("ok")));
      if (!exp.getBool("ok")) {
        if (const Json* w = exp.find("reason")) r.set("exportWhy", *w);
        if (const Json* b = exp.find("blocking")) r.set("blocking", *b);
      }
      return r;
    }
    if (op == "train") return trainModel(req, log);
    if (op == "datasets") {
      std::string root = req.str("dataDir");
      if (root.empty()) root = resolveDataRoot(".");
      return listDatasets(root);
    }
    if (op == "export") {
      const Json* layers = req.find("layers");
      if (!layers || !layers->isArr()) return failObj("export needs a \"layers\" array");
      long long inC = 1, inS = 28;
      std::string ds;
      resolveMeta(req, inC, inS, ds);
      return exportPyTorch(*layers, inC, inS, ds);
    }
    return failObj("unknown op '" + op + "'");
  } catch (const std::exception& e) {
    return failObj(std::string("internal error: ") + e.what());
  }
}

} // namespace cnnbuddy
