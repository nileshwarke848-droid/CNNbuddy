// CNNbuddy native core — PyTorch code export ("quick offline" path).
#include "export_py.hpp"

#include <set>
#include <sstream>

#include "shapes.hpp"

namespace cnnbuddy {
namespace {

const Json* paramsOfE(const Json& layer) {
  const Json* p = layer.find("params");
  return (p && p->isObj()) ? p : nullptr;
}
long long pintE(const Json* p, const std::string& k, long long d) { return p ? p->pyInt(k, d) : d; }
double pnumE(const Json* p, const std::string& k, double d) { return p ? p->num(k, d) : d; }
std::string pstrE(const Json* p, const std::string& k, const std::string& d) { return p ? p->str(k, d) : d; }

long long floorDivE(long long a, long long b) {
  long long q = a / b, rm = a % b;
  if (rm != 0 && ((rm < 0) != (b < 0))) --q;
  return q;
}

std::string fmtF(double v) {
  std::ostringstream o;
  o << v;
  return o.str();
}

Json refuse(const std::string& reason, const std::vector<std::string>& blocking) {
  Json r = Json::makeObj();
  r.set("ok", Json::of(false));
  r.set("reason", Json::of(reason));
  Json arr = Json::makeArr();
  for (const auto& b : blocking) arr.push(Json::of(b));
  r.set("blocking", std::move(arr));
  return r;
}

} // namespace

Json exportPyTorch(const Json& layers, long long inChannels, long long inputSize,
                   const std::string& datasetName) {
  if (!layers.isArr() || layers.size() == 0)
    return refuse("the canvas is empty — add blocks before exporting", {});

  // Shape records for honest per-line comments.
  Json records = simulateShapes(layers, inChannels, inputSize);

  long long spatial = inputSize, channels = inChannels, flat = -1;
  std::vector<std::string> entries;
  std::vector<std::string> blocking;
  std::set<std::string> blockingSet;
  bool needNoiseClass = false;
  const std::string IND = "            "; // 12 spaces inside nn.Sequential(

  auto blockIt = [&](const std::string& type) {
    if (!blockingSet.count(type)) { blockingSet.insert(type); blocking.push_back(type); }
  };
  auto rec = [&](size_t i) -> std::string {
    if (i >= records.size()) return "";
    const Json& r = records.at(i);
    return r.str("inShape") + " \xE2\x86\x92 " + r.str("outShape"); // "→"
  };
  auto push = [&](const std::string& line, const std::string& comment) {
    entries.push_back(IND + line + (comment.empty() ? "" : "  # " + comment));
  };

  for (size_t idx = 0; idx < layers.size(); ++idx) {
    const Json& layer = layers.at(idx);
    std::string t = layer.str("type");
    std::string label = layer.str("label", t);
    const Json* p = paramsOfE(layer);
    const std::string cmt = std::to_string(idx) + ": " + label + "  " + rec(idx);

    if (t == "start" || t == "end" || t == "note") {
      entries.push_back(IND + "# marker: " + label + " (no code)");
      continue;
    }
    if (t == "resblock" || t == "bottleneck" || t == "invertedresidual" ||
        t == "seblock" || t == "spatialattention") {
      blockIt(t);
      continue;
    }
    if (t == "pixelshuffle" && flat == -1) {
      long long r = pintE(p, "scale", 2);
      if (r < 1 || channels % (r * r) != 0)
        return refuse("Pixel Shuffle at block " + std::to_string(idx) +
                      " needs a divisible channel count — fix the canvas first",
                      {"pixelshuffle"});
    }

    // Below a Flatten some picture blocks are display-only on the canvas —
    // skip them loudly instead of emitting code that would crash.
    const bool pic = (t == "conv2d" || t == "maxpool" || t == "avgpool" || t == "gap" ||
                      t == "globalmaxpool" || t == "pad" || t == "upsample" ||
                      t == "convtranspose" || t == "pixelshuffle" || t == "adaptivepool");
    if (flat != -1 && pic && t != "gap" && t != "globalmaxpool") {
      entries.push_back(IND + "# " + cmt + " — below Flatten (display-only on the canvas), skipped");
      continue;
    }
    if (flat != -1 && t == "groupnorm") {
      entries.push_back(IND + "# " + cmt + " — GroupNorm below Flatten can't run in torch, skipped");
      continue;
    }
    if (flat != -1 && t == "dropout2d") {
      entries.push_back(IND + "# " + cmt + " — Dropout2D needs a picture, skipped");
      continue;
    }

    if (t == "conv2d") {
      long long f = pintE(p, "filters", 32), k = pintE(p, "kernel", 3);
      long long s = pintE(p, "stride", 1), pad = pintE(p, "padding", 1);
      long long groups = pintE(p, "groups", 1);
      std::ostringstream line;
      line << "nn.Conv2d(" << channels << ", " << f << ", kernel_size=" << k
           << ", stride=" << s << ", padding=" << pad;
      if (groups != 1) line << ", groups=" << groups;
      line << ")";
      push(line.str(), cmt);
      channels = f;
      spatial = floorDivE(spatial + 2 * pad - k, s) + 1;
    } else if (t == "activation") {
      std::string kind = pstrE(p, "kind", "relu");
      if (kind == "relu") push("nn.ReLU(inplace=True)", cmt);
      else if (kind == "sigmoid") push("nn.Sigmoid()", cmt);
      else if (kind == "tanh") push("nn.Tanh()", cmt);
      else if (kind == "gelu") push("nn.GELU()", cmt);
      else return refuse("activation '" + kind + "' is not in the native exporter yet", {});
    } else if (t == "maxpool" || t == "avgpool") {
      long long size = pintE(p, "size", 2), stride = pintE(p, "stride", 2);
      std::ostringstream line;
      line << (t == "maxpool" ? "nn.MaxPool2d(" : "nn.AvgPool2d(")
           << "kernel_size=" << size << ", stride=" << stride << ")";
      push(line.str(), cmt);
      spatial = floorDivE(spatial - size, stride) + 1;
    } else if (t == "gap") {
      push("nn.AdaptiveAvgPool2d((1, 1))", cmt);
      spatial = 1;
    } else if (t == "globalmaxpool") {
      push("nn.AdaptiveMaxPool2d((1, 1))", cmt);
      spatial = 1;
    } else if (t == "flatten") {
      push("nn.Flatten()", cmt);
      flat = channels * spatial * spatial;
    } else if (t == "dense") {
      long long units = pintE(p, "units", 128);
      if (flat == -1) {
        push("nn.Flatten()", cmt + " — implicit flatten before Dense");
        flat = channels * spatial * spatial;
      }
      std::ostringstream line;
      line << "nn.Linear(" << flat << ", " << units << ")";
      push(line.str(), cmt);
      flat = units;
    } else if (t == "dropout") {
      push("nn.Dropout(p=" + fmtF(pnumE(p, "rate", 0.5)) + ")", cmt);
    } else if (t == "dropout2d") {
      push("nn.Dropout2d(p=" + fmtF(pnumE(p, "rate", 0.5)) + ")", cmt);
    } else if (t == "alphadropout") {
      push("nn.AlphaDropout(p=" + fmtF(pnumE(p, "rate", 0.2)) + ")", cmt);
    } else if (t == "batchnorm") {
      if (flat != -1) push("nn.BatchNorm1d(" + std::to_string(flat) + ")", cmt);
      else push("nn.BatchNorm2d(" + std::to_string(channels) + ")", cmt);
    } else if (t == "groupnorm") {
      long long groups = pintE(p, "groups", 4);
      push("nn.GroupNorm(" + std::to_string(groups) + ", " + std::to_string(channels) + ")", cmt);
    } else if (t == "pad") {
      long long size = pintE(p, "size", 1);
      std::string kind = pstrE(p, "kind", "zero");
      if (kind == "zero") push("nn.ZeroPad2d(" + std::to_string(size) + ")", cmt);
      else if (kind == "reflect") push("nn.ReflectionPad2d(" + std::to_string(size) + ")", cmt);
      else if (kind == "replicate") push("nn.ReplicationPad2d(" + std::to_string(size) + ")", cmt);
      else return refuse("pad kind '" + kind + "' is not in the native exporter yet", {});
      spatial += 2 * size;
    } else if (t == "upsample") {
      double scale = pnumE(p, "scale", 2);
      std::string mode = pstrE(p, "mode", "nearest");
      std::ostringstream line;
      line << "nn.Upsample(scale_factor=" << scale << ", mode='" << mode << "'";
      if (mode == "bilinear") line << ", align_corners=False";
      if (mode != "nearest" && mode != "bilinear" && mode != "area")
        return refuse("resize mode '" + mode + "' is not in the native exporter yet", {});
      line << ")";
      push(line.str(), cmt);
      spatial = static_cast<long long>(spatial * scale + 1e-9);
    } else if (t == "convtranspose") {
      long long f = pintE(p, "filters", 32), k = pintE(p, "kernel", 3);
      long long s = pintE(p, "stride", 2), pad = pintE(p, "padding", 1);
      std::ostringstream line;
      line << "nn.ConvTranspose2d(" << channels << ", " << f << ", kernel_size=" << k
           << ", stride=" << s << ", padding=" << pad << ")";
      push(line.str(), cmt);
      channels = f;
      long long ns = (spatial - 1) * s - 2 * pad + k;
      spatial = ns < 1 ? 1 : ns;
    } else if (t == "adaptivepool") {
      long long size = pintE(p, "size", 4);
      std::string kind = pstrE(p, "kind", "avg");
      if (kind == "max") push("nn.AdaptiveMaxPool2d((" + std::to_string(size) + ", " +
                              std::to_string(size) + "))", cmt);
      else push("nn.AdaptiveAvgPool2d((" + std::to_string(size) + ", " +
                std::to_string(size) + "))", cmt);
      spatial = size;
    } else if (t == "pixelshuffle") {
      long long r = pintE(p, "scale", 2);
      push("nn.PixelShuffle(" + std::to_string(r) + ")", cmt);
      channels /= r * r;
      spatial *= r;
    } else if (t == "gaussnoise") {
      push("GaussianNoise(std=" + fmtF(pnumE(p, "std", 0.05)) + ")", cmt);
      needNoiseClass = true;
    } else {
      entries.push_back(IND + "# " + cmt + " — unknown to the native exporter, skipped");
    }
  }

  if (!blocking.empty()) {
    std::string names;
    for (size_t i = 0; i < blocking.size(); ++i) {
      if (i) names += ", ";
      names += blocking[i];
    }
    return refuse("the native quick export cannot emit these blocks yet: " + names +
                  ". They branch, so they need the small helper classes the full "
                  "CNNbuddy exporter writes — export from the main app, or remove them.",
                  blocking);
  }
  if (entries.empty()) return refuse("nothing exportable on this canvas", {});

  const long long params = estimateParams(layers, inChannels, inputSize);
  std::ostringstream code;
  code << "\"\"\"CNNbuddy export — quick offline path (nn.Sequential).\n"
       << "\n"
       << "Dataset : " << datasetName << " — input (N, " << inChannels << ", "
       << inputSize << ", " << inputSize << ")\n"
       << "Blocks  : " << layers.size() << "\n"
       << "Params  : \xE2\x89\x88" << params << " (architecture only — no weights included)\n"
       << "\n"
       << "Generated by the CNNbuddy native window (C++ core). Honest limits:\n"
       << "sequential blocks only; branching blocks are refused by name above.\n"
       << "\"\"\"\n"
       << "import torch\n"
       << "import torch.nn as nn\n\n";
  if (needNoiseClass) {
    code << "\nclass GaussianNoise(nn.Module):\n"
         << "    \"\"\"Training-only additive noise (CNNbuddy's Noise block).\"\"\"\n"
         << "    def __init__(self, std=0.05):\n"
         << "        super().__init__()\n"
         << "        self.std = std\n\n"
         << "    def forward(self, x):\n"
         << "        if self.training and self.std > 0:\n"
         << "            return x + torch.randn_like(x) * self.std\n"
         << "        return x\n";
  }
  code << "\n\nclass CNNbuddyModel(nn.Module):\n"
       << "    def __init__(self):\n"
       << "        super().__init__()\n"
       << "        self.net = nn.Sequential(\n";
  for (const auto& e : entries) code << e << ",\n";
  code << "        )\n\n"
       << "    def forward(self, x):\n"
       << "        return self.net(x)\n\n\n"
       << "if __name__ == \"__main__\":\n"
       << "    model = CNNbuddyModel()\n"
       << "    print(model)\n"
       << "    print(\"parameters:\", sum(p.numel() for p in model.parameters()))\n";

  Json out = Json::makeObj();
  out.set("ok", Json::of(true));
  out.set("code", Json::of(code.str()));
  out.set("params", Json::of(params));
  return out;
}

} // namespace cnnbuddy
