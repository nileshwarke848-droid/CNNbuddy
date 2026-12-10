#include "shapes.hpp"

namespace cnnbuddy {
namespace {

// Python floor division (a // b) — used wherever shapes.py floors.
long long floorDiv(long long a, long long b) {
  long long q = a / b;
  long long rm = a % b;
  if (rm != 0 && ((rm < 0) != (b < 0))) --q;
  return q;
}

std::string shape3(long long s, long long c) {
  return std::to_string(s) + "\xC3\x97" + std::to_string(s) + "\xC3\x97" + std::to_string(c);
}
std::string xshape(long long a, long long b, long long c) {
  return std::to_string(a) + "\xC3\x97" + std::to_string(b) + "\xC3\x97" + std::to_string(c);
}

const Json* paramsOf(const Json& layer) {
  const Json* p = layer.find("params");
  return (p && p->isObj()) ? p : nullptr;
}
// p.get(k, d) with p possibly missing (Python: layer.get("params", {}))
long long pint(const Json* p, const std::string& k, long long dflt) {
  return p ? p->pyInt(k, dflt) : dflt;
}
double pnum(const Json* p, const std::string& k, double dflt) {
  return p ? p->num(k, dflt) : dflt;
}
std::string pstr(const Json* p, const std::string& k, const std::string& dflt) {
  return p ? p->str(k, dflt) : dflt;
}

// One layer's shape transition, shared by simulateShapes() and walkDims().
// Returns false when the layer type is unknown to the simulator (the Python
// version then emits a record with no inShape/outShape — mirrored here by
// *true* with `displayOnly` unchanged state... see below).
struct StepOut {
  bool matched = false;      // false → unknown type: record without shapes
  long long spatial, channels, flat;
  std::string inShape, outShape;
  bool outShapeIsError = false;
};

StepOut applyLayer(const std::string& t, const Json* p, long long spatial, long long channels, long long flat) {
  StepOut r;
  r.matched = true;
  r.spatial = spatial;
  r.channels = channels;
  r.flat = flat;
  const bool isFlat = (flat != -1);
  auto keepFlat = [&](const std::string& sh) { r.inShape = sh; r.outShape = sh; };

  if (t == "conv2d") {
    long long filters = pint(p, "filters", 32);
    long long k = pint(p, "kernel", 3), s = pint(p, "stride", 1), pad = pint(p, "padding", 1);
    r.inShape = shape3(spatial, channels);
    long long ns = s != 0 ? floorDiv(spatial + 2 * pad - k, s) + 1 : -999999;
    r.outShape = xshape(ns, ns, filters);
    r.spatial = ns;
    r.channels = filters;
  } else if (t == "activation") {
    keepFlat(isFlat ? std::to_string(flat) : shape3(spatial, channels));
  } else if (t == "maxpool" || t == "avgpool") {
    long long size = pint(p, "size", 2), stride = pint(p, "stride", 2);
    long long ns = stride != 0 ? floorDiv(spatial - size, stride) + 1 : -999999;
    r.inShape = shape3(spatial, channels);
    r.outShape = xshape(ns, ns, channels);
    r.spatial = ns;
  } else if (t == "gap") {
    if (isFlat) {
      keepFlat(std::to_string(flat));
    } else {
      r.inShape = shape3(spatial, channels);
      r.outShape = xshape(1, 1, channels);
      r.spatial = 1;
    }
  } else if (t == "seblock") {
    keepFlat(isFlat ? std::to_string(flat) : shape3(spatial, channels));
  } else if (t == "globalmaxpool") {
    if (isFlat) {
      keepFlat(std::to_string(flat));
    } else {
      r.inShape = shape3(spatial, channels);
      r.outShape = xshape(1, 1, channels);
      r.spatial = 1;
    }
  } else if (t == "pad") {
    long long size = pint(p, "size", 1);
    if (isFlat) {
      keepFlat(std::to_string(flat));
    } else {
      long long ns = spatial + 2 * size;
      r.inShape = shape3(spatial, channels);
      r.outShape = xshape(ns, ns, channels);
      r.spatial = ns;
    }
  } else if (t == "upsample") {
    double scale = pnum(p, "scale", 2);
    if (isFlat) {
      keepFlat(std::to_string(flat));
    } else {
      long long ns = static_cast<long long>(spatial * scale + 1e-9);
      r.inShape = shape3(spatial, channels);
      r.outShape = xshape(ns, ns, channels);
      r.spatial = ns;
    }
  } else if (t == "convtranspose") {
    long long f = pint(p, "filters", 32), k = pint(p, "kernel", 3);
    long long s = pint(p, "stride", 2), pad = pint(p, "padding", 1);
    r.inShape = shape3(spatial, channels);
    long long ns = (spatial - 1) * s - 2 * pad + k;
    if (ns < 1) ns = 1;
    r.outShape = xshape(ns, ns, f);
    r.spatial = ns;
    r.channels = f;
  } else if (t == "pixelshuffle") {
    long long rr = pint(p, "scale", 2);
    r.inShape = shape3(spatial, channels);
    if (rr != 0 && channels % (rr * rr) == 0) {
      r.outShape = xshape(spatial * rr, spatial * rr, channels / (rr * rr));
      r.channels = channels / (rr * rr);
      r.spatial = spatial * rr;
    } else {
      r.outShape = "needs a divisible channel count";
      r.outShapeIsError = true;
    }
  } else if (t == "adaptivepool") {
    long long size = pint(p, "size", 4);
    if (isFlat) {
      keepFlat(std::to_string(flat));
    } else {
      r.inShape = shape3(spatial, channels);
      r.outShape = xshape(size, size, channels);
      r.spatial = size;
    }
  } else if (t == "groupnorm") {
    keepFlat(isFlat ? std::to_string(flat) : shape3(spatial, channels));
  } else if (t == "alphadropout" || t == "gaussnoise") {
    keepFlat(isFlat ? std::to_string(flat) : shape3(spatial, channels));
  } else if (t == "bottleneck") {
    long long f = pint(p, "filters", 32), s = pint(p, "stride", 1);
    r.inShape = shape3(spatial, channels);
    long long ns = s != 0 ? floorDiv(spatial - 1, s) + 1 : -999999;
    r.outShape = xshape(ns, ns, f * 4);
    r.spatial = ns;
    r.channels = f * 4;
  } else if (t == "invertedresidual") {
    long long f = pint(p, "filters", 32), s = pint(p, "stride", 1);
    r.inShape = shape3(spatial, channels);
    long long ns = s != 0 ? floorDiv(spatial - 1, s) + 1 : -999999;
    r.outShape = xshape(ns, ns, f);
    r.spatial = ns;
    r.channels = f;
  } else if (t == "spatialattention") {
    keepFlat(isFlat ? std::to_string(flat) : shape3(spatial, channels));
  } else if (t == "resblock") {
    long long f = pint(p, "filters", 32), s = pint(p, "stride", 1);
    r.inShape = shape3(spatial, channels);
    long long ns = s != 0 ? floorDiv(spatial - 1, s) + 1 : -999999;
    r.outShape = xshape(ns, ns, f);
    r.spatial = ns;
    r.channels = f;
  } else if (t == "dropout2d") {
    keepFlat(isFlat ? std::to_string(flat) : shape3(spatial, channels));
  } else if (t == "start" || t == "end" || t == "note") {
    r.inShape = "\xC2\xB7"; // "·"
    r.outShape = "\xC2\xB7";
  } else if (t == "batchnorm") {
    keepFlat(isFlat ? std::to_string(flat) : shape3(spatial, channels));
  } else if (t == "dropout") {
    r.inShape = isFlat ? std::to_string(flat) : shape3(spatial, channels);
    r.outShape = r.inShape;
  } else if (t == "flatten") {
    r.inShape = shape3(spatial, channels);
    r.flat = channels * spatial * spatial;
    r.outShape = std::to_string(r.flat);
  } else if (t == "dense") {
    long long units = pint(p, "units", 128);
    if (r.flat == -1) r.flat = channels * spatial * spatial;
    r.inShape = std::to_string(r.flat);
    r.outShape = std::to_string(units);
    r.flat = units;
  } else {
    r.matched = false; // unknown type: Python emits the record without shapes
  }
  return r;
}

} // namespace

Json simulateShapes(const Json& layers, long long inChannels, long long inputSize) {
  Json out = Json::makeArr();
  if (!layers.isArr()) return out;
  long long spatial = inputSize, channels = inChannels, flat = -1;
  for (size_t idx = 0; idx < layers.size(); ++idx) {
    const Json& layer = layers.at(idx);
    std::string t = layer.str("type");
    const Json* p = paramsOf(layer);
    Json rec = Json::makeObj();
    rec.set("index", Json::of(static_cast<long long>(idx)));
    rec.set("type", Json::of(t));
    rec.set("label", Json::of(layer.str("label", t)));
    StepOut r = applyLayer(t, p, spatial, channels, flat);
    if (r.matched) {
      rec.set("inShape", Json::of(r.inShape));
      rec.set("outShape", Json::of(r.outShape));
      spatial = r.spatial;
      channels = r.channels;
      flat = r.flat;
    }
    out.push(std::move(rec));
  }
  return out;
}

bool walkDims(const Json& layers, long long inChannels, long long inputSize,
              std::vector<ShapeStep>& steps, std::string& problem) {
  steps.clear();
  problem.clear();
  if (!layers.isArr()) { problem = "layers must be a JSON array"; return false; }
  long long spatial = inputSize, channels = inChannels, flat = -1;
  for (size_t idx = 0; idx < layers.size(); ++idx) {
    const Json& layer = layers.at(idx);
    std::string t = layer.str("type");
    const Json* p = paramsOf(layer);
    ShapeStep st;
    st.spatial = spatial;
    st.channels = channels;
    st.flat = flat;
    StepOut r = applyLayer(t, p, spatial, channels, flat);
    if (r.matched) {
      spatial = r.spatial;
      channels = r.channels;
      flat = r.flat;
      if (r.outShapeIsError) {
        st.ok = false;
        st.problem = "'" + t + "': " + r.outShape;
        problem = "layer " + std::to_string(idx) + " (" + t + "): " + r.outShape;
        steps.push_back(st);
        return false;
      }
      if ((t == "conv2d" || t == "maxpool" || t == "avgpool" || t == "pad" || t == "upsample" ||
           t == "convtranspose" || t == "bottleneck" || t == "invertedresidual" || t == "resblock") &&
          spatial <= 0) {
        st.ok = false;
        st.problem = "collapses to a non-positive size";
        problem = "layer " + std::to_string(idx) + " (" + t + "): the picture collapses to a non-positive size";
        steps.push_back(st);
        return false;
      }
    }
    steps.push_back(st);
  }
  return true;
}

long long finalLinearSize(const Json& layers, long long inChannels, long long inputSize) {
  long long spatial = inputSize, channels = inChannels, flat = -1;
  if (!layers.isArr()) return inChannels * inputSize * inputSize;
  for (size_t idx = 0; idx < layers.size(); ++idx) {
    const Json& layer = layers.at(idx);
    std::string t = layer.str("type");
    const Json* p = paramsOf(layer);
    if (t == "conv2d") {
      channels = pint(p, "filters", 32);
      long long k = pint(p, "kernel", 3), s = pint(p, "stride", 1), pad = pint(p, "padding", 1);
      spatial = s != 0 ? floorDiv(spatial + 2 * pad - k, s) + 1 : spatial;
    } else if (t == "maxpool" || t == "avgpool") {
      long long size = pint(p, "size", 2), stride = pint(p, "stride", 2);
      spatial = stride != 0 ? floorDiv(spatial - size, stride) + 1 : spatial;
    } else if (t == "gap" || t == "globalmaxpool") {
      spatial = 1;
    } else if (t == "pad") {
      spatial += 2 * pint(p, "size", 1);
    } else if (t == "upsample") {
      spatial = static_cast<long long>(spatial * pnum(p, "scale", 2) + 1e-9);
    } else if (t == "convtranspose") {
      long long s = pint(p, "stride", 2);
      long long ns = (spatial - 1) * s - 2 * pint(p, "padding", 1) + pint(p, "kernel", 3);
      spatial = ns < 1 ? 1 : ns;
      channels = pint(p, "filters", 32);
    } else if (t == "pixelshuffle") {
      long long rr = pint(p, "scale", 2);
      if (rr != 0 && channels % (rr * rr) == 0) {
        channels /= rr * rr;
        spatial *= rr;
      }
    } else if (t == "adaptivepool") {
      spatial = pint(p, "size", 4);
    } else if (t == "bottleneck") {
      long long s = pint(p, "stride", 1);
      spatial = s != 0 ? floorDiv(spatial - 1, s) + 1 : spatial;
      channels = pint(p, "filters", 32) * 4;
    } else if (t == "invertedresidual" || t == "resblock") {
      long long s = pint(p, "stride", 1);
      spatial = s != 0 ? floorDiv(spatial - 1, s) + 1 : spatial;
      channels = pint(p, "filters", 32);
    } else if (t == "flatten") {
      flat = channels * spatial * spatial;
    } else if (t == "dense") {
      if (flat == -1) flat = channels * spatial * spatial;
      flat = pint(p, "units", 128);
    }
  }
  if (flat == -1) flat = channels * spatial * spatial;
  return flat;
}

long long estimateParams(const Json& layers, long long inChannels, long long inputSize) {
  if (!layers.isArr()) return 0;
  long long spatial = inputSize, channels = inChannels, flat = -1;
  long long total = 0;
  for (size_t idx = 0; idx < layers.size(); ++idx) {
    const Json& layer = layers.at(idx);
    std::string t = layer.str("type");
    const Json* p = paramsOf(layer);
    if (t == "conv2d" && flat == -1) {
      long long f = pint(p, "filters", 32), k = pint(p, "kernel", 3);
      long long groups = pint(p, "groups", 1);
      if (groups < 1) groups = 1;
      long long g = channels / groups;
      total += k * k * g * f + f;
      long long s = pint(p, "stride", 1), pad = pint(p, "padding", 1);
      channels = f;
      spatial = s != 0 ? floorDiv(spatial + 2 * pad - k, s) + 1 : spatial;
    } else if (t == "dense") {
      long long units = pint(p, "units", 128);
      long long inSize = (flat == -1) ? channels * spatial * spatial : flat;
      total += inSize * units + units;
      flat = units;
    } else if (t == "batchnorm" || t == "groupnorm") {
      // gamma + beta (trainable); running stats are not trainable
      total += 2 * ((flat == -1) ? channels : flat);
    } else if (t == "seblock" && flat == -1) {
      long long red = pint(p, "reduction", 8);
      if (red < 1) red = 1;
      long long inner = channels / red;
      if (inner < 1) inner = 1;
      total += 2 * channels * inner + inner + channels;
    } else if (t == "resblock" && flat == -1) {
      long long f = pint(p, "filters", 32), k = 3;
      total += k * k * channels * f + f + k * k * f * f + f;
      if (channels != f) total += channels * f + f;
    } else if (t == "bottleneck" && flat == -1) {
      long long f = pint(p, "filters", 32);
      long long mid = channels * f + f + f * f * 9 + f + f * (f * 4) + f * 4;
      if (channels != f * 4) mid += channels * (f * 4) + f * 4;
      total += mid;
    } else if (t == "invertedresidual" && flat == -1) {
      long long f = pint(p, "filters", 32), e = pint(p, "expand", 4);
      long long inner = channels * e;
      total += channels * inner + inner + 9 * inner + inner + inner * f + f;
      long long s = pint(p, "stride", 1);
      if (channels != f || s > 1) total += channels * f + f;
    } else if (t == "maxpool" || t == "avgpool" || t == "gap" || t == "globalmaxpool" ||
               t == "adaptivepool" || t == "flatten" || t == "pad" || t == "upsample" ||
               t == "convtranspose" || t == "pixelshuffle" || t == "activation" ||
               t == "dropout" || t == "dropout2d" || t == "alphadropout" || t == "gaussnoise" ||
               t == "spatialattention" || t == "start" || t == "end" || t == "note") {
      // no trainable parameters
    } else if (t == "conv2d") {
      // conv below a Flatten: the display-only quirk — count nothing, keep walking
    }
    // update spatial/channels for picture-only layers that need it
    if (t == "maxpool" || t == "avgpool") {
      long long size = pint(p, "size", 2), stride = pint(p, "stride", 2);
      if (flat == -1) spatial = stride != 0 ? floorDiv(spatial - size, stride) + 1 : spatial;
    } else if ((t == "gap" || t == "globalmaxpool") && flat == -1) {
      spatial = 1;
    } else if (t == "pad" && flat == -1) {
      spatial += 2 * pint(p, "size", 1);
    } else if (t == "upsample" && flat == -1) {
      spatial = static_cast<long long>(spatial * pnum(p, "scale", 2) + 1e-9);
    } else if (t == "adaptivepool" && flat == -1) {
      spatial = pint(p, "size", 4);
    }
  }
  return total;
}

DatasetMeta datasetMeta(const std::string& name) {
  // Mirrors shared/dataset_meta.json — scripts/check_simulators.py asserts
  // these stay in sync with the file (single source of truth for the repo).
  DatasetMeta m;
  if (name == "cifar10") {
    m.inChannels = 3;
    m.inputSize = 32;
    m.numClasses = 10;
  } else if (name == "mnist" || name == "fashion") {
    m.inChannels = 1;
    m.inputSize = 28;
    m.numClasses = 10;
  }
  return m;
}

} // namespace cnnbuddy
