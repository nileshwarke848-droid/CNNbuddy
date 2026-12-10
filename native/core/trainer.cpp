// CNNbuddy native core — local trainer (pure C++17, no dependencies).
// Forward + backward + SGD with momentum for the sequential subset of
// CNNbuddy layers, trained on a deterministic in-binary synthetic dataset.
#include "trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numeric>
#include <thread>

#include "dataset.hpp"
#include "shapes.hpp"

namespace cnnbuddy {
namespace {

// ---------------------------------------------------------------------------
// Small tensor: N×C×H×W, float32, row-major (CNNbuddy's C×H×W per sample).
// ---------------------------------------------------------------------------
struct Tensor {
  int n = 0, c = 0, h = 0, w = 0;
  std::vector<float> d;
  void resize(int n_, int c_, int h_, int w_) {
    n = n_; c = c_; h = h_; w = w_;
    d.assign(static_cast<size_t>(n) * c * h * w, 0.f);
  }
  size_t sampleStride() const { return static_cast<size_t>(c) * h * w; }
  float* sample(int ni) { return d.data() + sampleStride() * ni; }
  const float* sample(int ni) const { return d.data() + sampleStride() * ni; }
};

// Deterministic RNG (xorshift64* + Box-Muller) — same run, same numbers.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
  uint64_t next() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return s * 0x2545F4914F6CDD1DULL;
  }
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  double gauss() {
    double u1 = uniform(); if (u1 < 1e-12) u1 = 1e-12;
    double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  int range(int n) { return n > 0 ? static_cast<int>(next() % static_cast<uint64_t>(n)) : 0; }
};


// Parallelise a range across hardware threads. Each chunk runs a body that is
// independently correct (disjoint outputs, or a per-unit serial reduction in a
// fixed order), so results stay bit-identical to the single-threaded build.
void parallelFor(size_t count, size_t minGrain,
                 const std::function<void(size_t, size_t)>& body) {
  if (count == 0) return;
  unsigned t = std::thread::hardware_concurrency();
  if (t == 0) t = 1;
  const size_t chunks = count / std::max<size_t>(1, minGrain) + 1;
  if (chunks < t) t = static_cast<unsigned>(chunks);
  if (t <= 1) { body(0, count); return; }
  std::vector<std::thread> pool;
  pool.reserve(t);
  const size_t per = (count + t - 1) / t;
  for (unsigned k = 0; k < t; ++k) {
    const size_t b = static_cast<size_t>(k) * per;
    const size_t e = std::min(count, b + per);
    if (b >= e) break;
    pool.emplace_back(body, b, e);
  }
  for (auto& th : pool) th.join();
}

long long floorDivLL(long long a, long long b) {
  long long q = a / b, rm = a % b;
  if (rm != 0 && ((rm < 0) != (b < 0))) --q;
  return q;
}

// ---------------------------------------------------------------------------
// Compiled op
// ---------------------------------------------------------------------------
enum class K { Pass, Conv, Act, MaxPool, AvgPool, Flatten, Dense, Dropout, BatchNorm, Unsupported };

struct Op {
  K k = K::Pass;
  std::string type;            // original layer type (messages, reports)
  int idx = -1;                // layer index in the graph
  std::string why;             // why unsupported
  // dims
  int inC = 0, inH = 0, inW = 0, outC = 0, outH = 0, outW = 0;
  // conv
  int f = 0, kk = 1, s = 1, pad = 0;
  int act = 0;                 // 0 relu, 1 sigmoid, 2 tanh
  int pSize = 0, pStride = 0;  // pool (gap: pSize = full spatial)
  int units = 0;
  float rate = 0.f;
  bool hasWeights = false;
  std::vector<float> W, B, gW, gB, vW, vB;      // conv / dense
  std::vector<float> gm, bt, gGm, gBt, vGm, vBt; // batchnorm
  std::vector<float> rMean, rVar;                // batchnorm running stats
  // forward caches
  Tensor xin, xout, dxin;
  std::vector<int> argmax;         // maxpool: absolute flat index of the winner
  std::vector<uint8_t> mask;       // dropout keep-mask
  std::vector<float> xhat, invStd; // batchnorm
};

const Json* paramsOfL(const Json& layer) {
  const Json* p = layer.find("params");
  return (p && p->isObj()) ? p : nullptr;
}
long long pintL(const Json* p, const std::string& k, long long d) { return p ? p->pyInt(k, d) : d; }
double pnumL(const Json* p, const std::string& k, double d) { return p ? p->num(k, d) : d; }
std::string pstrL(const Json* p, const std::string& k, const std::string& d) { return p ? p->str(k, d) : d; }

bool compileOps(const Json& layers, long long inChannels, long long inputSize,
                std::vector<Op>& ops, std::string& err) {
  ops.clear();
  err.clear();
  if (!layers.isArr() || layers.size() == 0) { err = "the canvas is empty — add some blocks first"; return false; }
  long long spatial = inputSize, channels = inChannels, flat = -1;

  for (size_t idx = 0; idx < layers.size(); ++idx) {
    const Json& layer = layers.at(idx);
    std::string t = layer.str("type");
    const Json* p = paramsOfL(layer);
    Op op;
    op.type = t;
    op.idx = static_cast<int>(idx);
    auto inPic = [&]() {
      if (flat == -1) { op.inC = static_cast<int>(channels); op.inH = op.inW = static_cast<int>(spatial); }
      else { op.inC = static_cast<int>(flat); op.inH = op.inW = 1; }
    };

    if (t == "start" || t == "end" || t == "note") {
      op.k = K::Pass;
    } else if (t == "conv2d") {
      inPic();
      long long f = pintL(p, "filters", 32), k = pintL(p, "kernel", 3);
      long long s = pintL(p, "stride", 1), pad = pintL(p, "padding", 1);
      long long groups = pintL(p, "groups", 1);
      if (flat != -1) { op.k = K::Unsupported; op.why = "a picture layer below Flatten has nothing to slide over"; }
      else if (groups != 1) { op.k = K::Unsupported; op.why = "grouped / depthwise conv (native v1 trains plain convs only)"; }
      else if (k < 1 || s < 1) { op.k = K::Unsupported; op.why = "kernel/stride must be >= 1"; }
      else {
        long long ns = floorDivLL(spatial + 2 * pad - k, s) + 1;
        if (ns <= 0) { op.k = K::Unsupported; op.why = "the picture collapses to a non-positive size"; }
        else {
          op.k = K::Conv; op.hasWeights = true;
          op.f = static_cast<int>(f); op.kk = static_cast<int>(k); op.s = static_cast<int>(s); op.pad = static_cast<int>(pad);
          op.outC = op.f; op.outH = op.outW = static_cast<int>(ns);
          spatial = ns; channels = f;
        }
      }
    } else if (t == "activation") {
      inPic();
      op.outC = op.inC; op.outH = op.inH; op.outW = op.inW;
      std::string kind = pstrL(p, "kind", "relu");
      if (kind == "relu") op.act = 0;
      else if (kind == "sigmoid") op.act = 1;
      else if (kind == "tanh") op.act = 2;
      else { op.k = K::Unsupported; op.why = "activation '" + kind + "' (native v1: relu / sigmoid / tanh)"; }
      if (op.k != K::Unsupported) op.k = K::Act;
    } else if (t == "maxpool" || t == "avgpool") {
      inPic();
      long long size = pintL(p, "size", 2), stride = pintL(p, "stride", 2);
      if (flat != -1) { op.k = K::Unsupported; op.why = "pooling below Flatten has no grid left"; }
      else if (size < 1 || stride < 1) { op.k = K::Unsupported; op.why = "pool size/stride must be >= 1"; }
      else {
        long long ns = floorDivLL(spatial - size, stride) + 1;
        if (ns <= 0) { op.k = K::Unsupported; op.why = "the picture collapses to a non-positive size"; }
        else {
          op.k = (t == "maxpool") ? K::MaxPool : K::AvgPool;
          op.pSize = static_cast<int>(size); op.pStride = static_cast<int>(stride);
          op.outC = op.inC; op.outH = op.outW = static_cast<int>(ns);
          spatial = ns;
        }
      }
    } else if (t == "gap") {
      inPic();
      if (flat != -1) { op.k = K::Pass; } // nothing left to pool — display-only, like shapes.py
      else {
        op.k = K::AvgPool;
        op.pSize = static_cast<int>(spatial); op.pStride = static_cast<int>(spatial);
        op.outC = op.inC; op.outH = op.outW = 1;
        spatial = 1;
      }
    } else if (t == "flatten") {
      inPic();
      if (flat != -1) { op.k = K::Pass; }
      else {
        op.k = K::Flatten;
        op.outC = static_cast<int>(channels * spatial * spatial); op.outH = op.outW = 1;
        flat = channels * spatial * spatial;
      }
    } else if (t == "dense") {
      inPic();
      long long units = pintL(p, "units", 128);
      if (units < 1) { op.k = K::Unsupported; op.why = "Dense needs at least 1 unit"; }
      else {
        op.k = K::Dense; op.hasWeights = true; op.units = static_cast<int>(units);
        op.outC = op.units; op.outH = op.outW = 1;
        flat = units;
      }
    } else if (t == "dropout") {
      inPic();
      op.outC = op.inC; op.outH = op.inH; op.outW = op.inW;
      double rate = pnumL(p, "rate", 0.5);
      if (rate < 0 || rate >= 1) { op.k = K::Unsupported; op.why = "dropout rate must be in [0, 1)"; }
      else { op.k = K::Dropout; op.rate = static_cast<float>(rate); }
    } else if (t == "batchnorm") {
      inPic();
      op.outC = op.inC; op.outH = op.inH; op.outW = op.inW;
      op.k = K::BatchNorm; op.hasWeights = true;
    } else {
      op.k = K::Unsupported;
      if (t == "groupnorm") op.why = "groupnorm (planned — same maths as batchnorm, grouped)";
      else if (t == "globalmaxpool") op.why = "global max pool (native v1 trains global *average* pool)";
      else if (t == "pad" || t == "upsample" || t == "convtranspose" || t == "pixelshuffle" || t == "adaptivepool")
        op.why = "shape-change block — shapes/exports yes, native v1 training not yet";
      else if (t == "resblock" || t == "bottleneck" || t == "invertedresidual" || t == "seblock" || t == "spatialattention")
        op.why = "branching block — the native v1 trainer is sequential (the full app trains these)";
      else if (t == "dropout2d" || t == "alphadropout" || t == "gaussnoise")
        op.why = "training-time regulariser not implemented in native v1";
      else op.why = "not implemented in native v1";
    }
    ops.push_back(std::move(op));
  }

  for (const Op& op : ops) {
    if (op.k == K::Unsupported) {
      err = "layer " + std::to_string(op.idx) + " (" + op.type + "): " + op.why;
      return false;
    }
  }
  return true;
}

void initWeights(std::vector<Op>& ops, long long seed) {
  Rng rng(static_cast<uint64_t>(seed) * 1000003ULL + 7ULL);
  for (Op& op : ops) {
    if (!op.hasWeights) continue;
    if (op.k == K::Conv) {
      const size_t fanIn = static_cast<size_t>(op.inC) * op.kk * op.kk;
      const float scale = static_cast<float>(std::sqrt(2.0 / std::max<size_t>(1, fanIn)));
      op.W.resize(static_cast<size_t>(op.outC) * op.inC * op.kk * op.kk);
      for (float& v : op.W) v = scale * static_cast<float>(rng.gauss());
      op.B.assign(op.outC, 0.f);
    } else if (op.k == K::Dense) {
      const float scale = static_cast<float>(std::sqrt(2.0 / std::max(1, op.inC)));
      op.W.resize(static_cast<size_t>(op.outC) * op.inC);
      for (float& v : op.W) v = scale * static_cast<float>(rng.gauss());
      op.B.assign(op.outC, 0.f);
    } else if (op.k == K::BatchNorm) {
      op.gm.assign(op.inC, 1.f);
      op.bt.assign(op.inC, 0.f);
      op.rMean.assign(op.inC, 0.f);
      op.rVar.assign(op.inC, 1.f);
    }
    op.gW.assign(op.W.size(), 0.f); op.gB.assign(op.B.size(), 0.f);
    op.vW.assign(op.W.size(), 0.f); op.vB.assign(op.B.size(), 0.f);
    op.gGm.assign(op.gm.size(), 0.f); op.gBt.assign(op.bt.size(), 0.f);
    op.vGm.assign(op.gm.size(), 0.f); op.vBt.assign(op.bt.size(), 0.f);
  }
}

// ---------------------------------------------------------------------------
// Synthetic dataset: circle / cross / square, deterministic.
// ---------------------------------------------------------------------------
void drawShapeBase(int cls, int h, int w, Rng& rng, std::vector<float>& base) {
  const int cx = h / 2 + rng.range(std::max(1, h / 4)) - h / 8;
  const int cy = w / 2 + rng.range(std::max(1, w / 4)) - w / 8;
  const int r = std::max(3, h / 6 + rng.range(std::max(1, h / 8)));
  const int th = 1 + rng.range(2);
  base.assign(static_cast<size_t>(h) * w, 0.f);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int dx = x - cx, dy = y - cy;
      bool inside = false;
      if (cls == 0) {
        inside = (dx * dx + dy * dy) <= r * r;                       // filled circle
      } else if (cls == 1) {
        inside = (std::abs(dx - dy) <= th || std::abs(dx + dy) <= th) &&
                 std::max(std::abs(dx), std::abs(dy)) <= r;          // X
      } else {
        inside = std::abs(dx) <= r && std::abs(dy) <= r;             // filled square
      }
      float v = inside ? 1.f : 0.f;
      v += static_cast<float>(rng.gauss()) * 0.08f;                  // sensor noise
      base[static_cast<size_t>(y) * w + x] = std::min(1.f, std::max(0.f, v));
    }
  }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
const Tensor* forwardOps(std::vector<Op>& ops, Tensor& input, bool train, Rng* rng) {
  const Tensor* cur = &input;
  for (Op& op : ops) {
    switch (op.k) {
      case K::Pass:
      case K::Unsupported:
        break;
      case K::Conv: {
        op.xin = *cur;
        const int N = op.xin.n, C = op.inC, H = op.inH, W = op.inW;
        op.xout.resize(N, op.outC, op.outH, op.outW);
        const float* x = op.xin.d.data();
        float* y = op.xout.d.data();
        const size_t inHW = static_cast<size_t>(H) * W, outHW = static_cast<size_t>(op.outH) * op.outW;
        const size_t kkw = static_cast<size_t>(op.kk) * op.kk;
        const size_t planeCount = static_cast<size_t>(N) * op.outC;
        parallelFor(planeCount, static_cast<size_t>(op.outC), [&](size_t b, size_t e) {
          for (size_t idx = b; idx < e; ++idx) {
            const int ni = static_cast<int>(idx / op.outC);
            const int of = static_cast<int>(idx % op.outC);
            const float* xs = x + static_cast<size_t>(ni) * C * inHW;
            const float* wRow = op.W.data() + static_cast<size_t>(of) * C * kkw;
            float* yRow = y + (static_cast<size_t>(ni) * op.outC + of) * outHW;
            const float bias = op.B[of];
            for (int oh = 0; oh < op.outH; ++oh) {
              for (int ow = 0; ow < op.outW; ++ow) {
                float acc = bias;
                const int ih0 = oh * op.s - op.pad, iw0 = ow * op.s - op.pad;
                for (int ic = 0; ic < C; ++ic) {
                  const float* xsC = xs + static_cast<size_t>(ic) * inHW;
                  const float* wC = wRow + static_cast<size_t>(ic) * kkw;
                  for (int kh = 0; kh < op.kk; ++kh) {
                    const int ih = ih0 + kh;
                    if (ih < 0 || ih >= H) continue;
                    const float* xsR = xsC + static_cast<size_t>(ih) * W;
                    const float* wR = wC + static_cast<size_t>(kh) * op.kk;
                    for (int kw = 0; kw < op.kk; ++kw) {
                      const int iw = iw0 + kw;
                      if (iw < 0 || iw >= W) continue;
                      acc += wR[kw] * xsR[iw];
                    }
                  }
                }
                yRow[static_cast<size_t>(oh) * op.outW + ow] = acc;
              }
            }
          }
        });
        cur = &op.xout;
        break;
      }
      case K::Act: {
        op.xin = *cur;
        op.xout = op.xin;
        for (float& v : op.xout.d) {
          if (op.act == 0) {          // relu
            if (v < 0.f) v = 0.f;
          } else if (op.act == 1) {   // sigmoid
            v = 1.f / (1.f + std::exp(-v));
          } else {                    // tanh
            v = std::tanh(v);
          }
        }
        cur = &op.xout;
        break;
      }
      case K::MaxPool: {
        op.xin = *cur;
        const int N = op.xin.n, C = op.inC, H = op.inH, Wd = op.inW;
        op.xout.resize(N, op.outC, op.outH, op.outW);
        op.argmax.assign(op.xout.d.size(), 0);
        const size_t inHW = static_cast<size_t>(H) * Wd;
        for (int ni = 0; ni < N; ++ni) {
          const float* xs = op.xin.sample(ni);
          float* ys = op.xout.sample(ni);
          for (int oc = 0; oc < C; ++oc) {
            const float* xsC = xs + static_cast<size_t>(oc) * inHW;
            for (int oh = 0; oh < op.outH; ++oh) {
              for (int ow = 0; ow < op.outW; ++ow) {
                float best = -3.4e38f;
                int bestFlat = 0;
                const int ih0 = oh * op.pStride, iw0 = ow * op.pStride;
                for (int kh = 0; kh < op.pSize; ++kh) {
                  const int ih = ih0 + kh;
                  if (ih >= H) break;
                  const float* xsR = xsC + static_cast<size_t>(ih) * Wd;
                  for (int kw = 0; kw < op.pSize; ++kw) {
                    const int iw = iw0 + kw;
                    if (iw >= Wd) break;
                    const float v = xsR[iw];
                    if (v > best) {
                      best = v;
                      bestFlat = static_cast<int>(static_cast<size_t>(oc) * inHW + ih * Wd + iw);
                    }
                  }
                }
                const size_t o = (static_cast<size_t>(oc) * op.outH + oh) * op.outW + ow;
                ys[o] = best;
                op.argmax[o] = static_cast<int>(static_cast<size_t>(ni) * C * inHW) + bestFlat;
              }
            }
          }
        }
        cur = &op.xout;
        break;
      }
      case K::AvgPool: {
        op.xin = *cur;
        const int N = op.xin.n, C = op.inC, H = op.inH, Wd = op.inW;
        op.xout.resize(N, C, op.outH, op.outW);
        const size_t inHW = static_cast<size_t>(H) * Wd;
        for (int ni = 0; ni < N; ++ni) {
          const float* xs = op.xin.sample(ni);
          float* ys = op.xout.sample(ni);
          for (int oc = 0; oc < C; ++oc) {
            const float* xsC = xs + static_cast<size_t>(oc) * inHW;
            for (int oh = 0; oh < op.outH; ++oh) {
              for (int ow = 0; ow < op.outW; ++ow) {
                float acc = 0.f;
                int cnt = 0;
                const int ih0 = oh * op.pStride, iw0 = ow * op.pStride;
                for (int kh = 0; kh < op.pSize; ++kh) {
                  const int ih = ih0 + kh;
                  if (ih >= H) break;
                  const float* xsR = xsC + static_cast<size_t>(ih) * Wd;
                  for (int kw = 0; kw < op.pSize; ++kw) {
                    const int iw = iw0 + kw;
                    if (iw >= Wd) break;
                    acc += xsR[iw];
                    ++cnt;
                  }
                }
                ys[(static_cast<size_t>(oc) * op.outH + oh) * op.outW + ow] = cnt ? acc / cnt : 0.f;
              }
            }
          }
        }
        cur = &op.xout;
        break;
      }
      case K::Flatten: {
        op.xin = *cur;
        op.xout.resize(op.xin.n, op.outC, 1, 1);
        op.xout.d = op.xin.d; // same numbers, new shape
        cur = &op.xout;
        break;
      }
      case K::Dense: {
        op.xin = *cur;
        const int N = op.xin.n, IN = op.inC;
        op.xout.resize(N, op.outC, 1, 1);
        parallelFor(static_cast<size_t>(N), 4, [&](size_t b, size_t e) {
          for (size_t niS = b; niS < e; ++niS) {
            const float* xs = op.xin.sample(static_cast<int>(niS));
            float* ys = op.xout.sample(static_cast<int>(niS));
            for (int o = 0; o < op.outC; ++o) {
              const float* wRow = op.W.data() + static_cast<size_t>(o) * IN;
              float acc = op.B[o];
              for (int i = 0; i < IN; ++i) acc += wRow[i] * xs[i];
              ys[o] = acc;
            }
          }
        });
        cur = &op.xout;
        break;
      }
      case K::Dropout: {
        op.xin = *cur;
        op.xout = op.xin;
        if (train && op.rate > 0.f && rng) {
          op.mask.resize(op.xout.d.size());
          const float scale = 1.f / (1.f - op.rate);
          for (size_t i = 0; i < op.xout.d.size(); ++i) {
            const bool keep = rng->uniform() >= op.rate;
            op.mask[i] = keep ? 1 : 0;
            op.xout.d[i] = keep ? op.xout.d[i] * scale : 0.f;
          }
        } else {
          op.mask.clear();
        }
        cur = &op.xout;
        break;
      }
      case K::BatchNorm: {
        op.xin = *cur;
        const int N = op.xin.n, C = op.inC, H = op.inH, Wd = op.inW;
        const int hw = H * Wd;
        const int cnt = N * hw;
        op.xout.resize(N, C, H, Wd);
        op.xhat.resize(static_cast<size_t>(N) * C * hw);
        op.invStd.assign(C, 1.f);
        const float eps = 1e-5f;
        for (int ch = 0; ch < C; ++ch) {
          double mean = 0.0, var = 0.0;
          for (int ni = 0; ni < N; ++ni) {
            const float* xs = op.xin.sample(ni) + static_cast<size_t>(ch) * hw;
            for (int i = 0; i < hw; ++i) mean += xs[i];
          }
          mean /= cnt;
          for (int ni = 0; ni < N; ++ni) {
            const float* xs = op.xin.sample(ni) + static_cast<size_t>(ch) * hw;
            for (int i = 0; i < hw; ++i) {
              const double dv = xs[i] - mean;
              var += dv * dv;
            }
          }
          var /= cnt;
          float invStd;
          if (train) {
            invStd = static_cast<float>(1.0 / std::sqrt(var + eps));
            op.rMean[ch] = 0.9f * op.rMean[ch] + 0.1f * static_cast<float>(mean);
            op.rVar[ch] = 0.9f * op.rVar[ch] + 0.1f * static_cast<float>(var);
          } else {
            invStd = static_cast<float>(1.0 / std::sqrt(op.rVar[ch] + eps));
            mean = op.rMean[ch];
          }
          op.invStd[ch] = invStd;
          const float g = op.gm[ch], b = op.bt[ch];
          for (int ni = 0; ni < N; ++ni) {
            const float* xs = op.xin.sample(ni) + static_cast<size_t>(ch) * hw;
            float* xo = op.xout.sample(ni) + static_cast<size_t>(ch) * hw;
            float* xh = op.xhat.data() + (static_cast<size_t>(ni) * C + ch) * hw;
            for (int i = 0; i < hw; ++i) {
              const float xh_i = static_cast<float>((xs[i] - mean) * invStd);
              xh[i] = xh_i;
              xo[i] = g * xh_i + b;
            }
          }
        }
        cur = &op.xout;
        break;
      }
    }
  }
  return cur;
}

// ---------------------------------------------------------------------------
// Softmax cross-entropy + its gradient
// ---------------------------------------------------------------------------
struct LossOut { float loss; float acc; Tensor grad; };

LossOut softmaxCE(const Tensor& logits, const std::vector<int>& labels) {
  LossOut out;
  out.grad.resize(logits.n, logits.c, 1, 1);
  double loss = 0.0;
  int correct = 0;
  const int N = logits.n, U = logits.c;
  for (int ni = 0; ni < N; ++ni) {
    const float* z = logits.sample(ni);
    const int y = std::min(labels[ni], U - 1);
    float mx = z[0];
    for (int u = 1; u < U; ++u) if (z[u] > mx) mx = z[u];
    float sum = 0.f;
    for (int u = 0; u < U; ++u) sum += std::exp(z[u] - mx);
    const float py = std::exp(z[y] - mx) / sum;
    loss += -std::log(std::max(py, 1e-12f));
    int arg = 0;
    for (int u = 1; u < U; ++u) if (z[u] > z[arg]) arg = u;
    if (arg == y) ++correct;
    float* g = out.grad.sample(ni);
    for (int u = 0; u < U; ++u) {
      const float p = std::exp(z[u] - mx) / sum;
      g[u] = (p - (u == y ? 1.f : 0.f)) / N;
    }
  }
  out.loss = static_cast<float>(loss / std::max(1, N));
  out.acc = static_cast<float>(correct) / std::max(1, N);
  return out;
}

// ---------------------------------------------------------------------------
// Backward (weights are only read here; the update step mutates them later)
// ---------------------------------------------------------------------------
void backwardOps(std::vector<Op>& ops, Tensor& glogits) {
  Tensor* gcur = &glogits;
  for (int i = static_cast<int>(ops.size()) - 1; i >= 0; --i) {
    Op& op = ops[i];
    switch (op.k) {
      case K::Pass:
      case K::Unsupported:
        break;
      case K::Conv: {
        const int N = op.xin.n, C = op.inC, H = op.inH, Wd = op.inW;
        op.dxin.resize(N, C, H, Wd);
        const size_t inHW = static_cast<size_t>(H) * Wd, outHW = static_cast<size_t>(op.outH) * op.outW;
        const size_t kkw = static_cast<size_t>(op.kk) * op.kk;
        // Phase A — weight grads: one output channel per unit of work; each
        // channel reduces over samples in a fixed order → deterministic.
        parallelFor(static_cast<size_t>(op.outC), 1, [&](size_t b, size_t e) {
          for (size_t ofS = b; ofS < e; ++ofS) {
            const int of = static_cast<int>(ofS);
            float* gwRow = op.gW.data() + static_cast<size_t>(of) * C * kkw;
            for (int ni = 0; ni < N; ++ni) {
              const float* xs = op.xin.sample(ni);
              const float* goRow = gcur->sample(ni) + static_cast<size_t>(of) * outHW;
              for (int oh = 0; oh < op.outH; ++oh) {
                for (int ow = 0; ow < op.outW; ++ow) {
                  const float gy = goRow[static_cast<size_t>(oh) * op.outW + ow];
                  if (gy == 0.f) continue;
                  op.gB[of] += gy;
                  const int ih0 = oh * op.s - op.pad, iw0 = ow * op.s - op.pad;
                  for (int ic = 0; ic < C; ++ic) {
                    const float* xsC = xs + static_cast<size_t>(ic) * inHW;
                    const float* wC = op.W.data() + (static_cast<size_t>(of) * C + ic) * kkw;
                    float* gwC = gwRow + static_cast<size_t>(ic) * kkw;
                    for (int kh = 0; kh < op.kk; ++kh) {
                      const int ih = ih0 + kh;
                      if (ih < 0 || ih >= H) continue;
                      const float* xsR = xsC + static_cast<size_t>(ih) * Wd;
                      const float* wR = wC + static_cast<size_t>(kh) * op.kk;
                      float* gwR = gwC + static_cast<size_t>(kh) * op.kk;
                      for (int kw = 0; kw < op.kk; ++kw) {
                        const int iw = iw0 + kw;
                        if (iw < 0 || iw >= Wd) continue;
                        gwR[kw] += gy * xsR[iw];
                      }
                    }
                  }
                }
              }
            }
          }
        });
        // Phase B — input grads: one sample per unit of work (disjoint writes).
        parallelFor(static_cast<size_t>(N), 4, [&](size_t b, size_t e) {
          for (size_t niS = b; niS < e; ++niS) {
            const int ni = static_cast<int>(niS);
            const float* xs = op.xin.sample(ni);
            float* gi = op.dxin.sample(ni);
            for (int of = 0; of < op.outC; ++of) {
              const float* goRow = gcur->sample(ni) + static_cast<size_t>(of) * outHW;
              const float* wRow = op.W.data() + static_cast<size_t>(of) * C * kkw;
              for (int oh = 0; oh < op.outH; ++oh) {
                for (int ow = 0; ow < op.outW; ++ow) {
                  const float gy = goRow[static_cast<size_t>(oh) * op.outW + ow];
                  if (gy == 0.f) continue;
                  const int ih0 = oh * op.s - op.pad, iw0 = ow * op.s - op.pad;
                  for (int ic = 0; ic < C; ++ic) {
                    const float* xsC = xs + static_cast<size_t>(ic) * inHW;
                    float* giC = gi + static_cast<size_t>(ic) * inHW;
                    const float* wC = wRow + static_cast<size_t>(ic) * kkw;
                    for (int kh = 0; kh < op.kk; ++kh) {
                      const int ih = ih0 + kh;
                      if (ih < 0 || ih >= H) continue;
                      const float* xsR = xsC + static_cast<size_t>(ih) * Wd;
                      float* giR = giC + static_cast<size_t>(ih) * Wd;
                      const float* wR = wC + static_cast<size_t>(kh) * op.kk;
                      for (int kw = 0; kw < op.kk; ++kw) {
                        const int iw = iw0 + kw;
                        if (iw < 0 || iw >= Wd) continue;
                        giR[iw] += gy * wR[kw];
                      }
                    }
                  }
                }
              }
            }
          }
        });
        gcur = &op.dxin;
        break;
      }
      case K::Act: {
        op.dxin.resize(op.xin.n, op.xin.c, op.xin.h, op.xin.w);
        const float* go = gcur->d.data();
        const float* xi = op.xin.d.data();
        const float* yo = op.xout.d.data();
        float* gi = op.dxin.d.data();
        const size_t n = op.xin.d.size();
        if (op.act == 0) {                 // relu
          for (size_t j = 0; j < n; ++j) gi[j] = xi[j] > 0.f ? go[j] : 0.f;
        } else if (op.act == 1) {          // sigmoid: y*(1-y)
          for (size_t j = 0; j < n; ++j) gi[j] = go[j] * yo[j] * (1.f - yo[j]);
        } else {                           // tanh: 1-y^2
          for (size_t j = 0; j < n; ++j) gi[j] = go[j] * (1.f - yo[j] * yo[j]);
        }
        gcur = &op.dxin;
        break;
      }
      case K::MaxPool: {
        op.dxin.resize(op.xin.n, op.xin.c, op.xin.h, op.xin.w); // zero-filled
        const float* go = gcur->d.data();
        float* gi = op.dxin.d.data();
        for (size_t o = 0; o < op.xout.d.size(); ++o) {
          gi[op.argmax[o]] += go[o];
        }
        gcur = &op.dxin;
        break;
      }
      case K::AvgPool: {
        op.dxin.resize(op.xin.n, op.xin.c, op.xin.h, op.xin.w);
        const int N = op.xin.n, C = op.inC, H = op.inH, Wd = op.inW;
        const size_t inHW = static_cast<size_t>(H) * Wd, outHW = static_cast<size_t>(op.outH) * op.outW;
        const float* go = gcur->d.data();
        float* gi = op.dxin.d.data();
        for (int ni = 0; ni < N; ++ni) {
          for (int oc = 0; oc < C; ++oc) {
            for (int oh = 0; oh < op.outH; ++oh) {
              for (int ow = 0; ow < op.outW; ++ow) {
                const float gy = go[(static_cast<size_t>(ni) * C + oc) * outHW + oh * op.outW + ow];
                if (gy == 0.f) continue;
                // same window walk as forward — same count, same share
                int cnt = 0;
                const int ih0 = oh * op.pStride, iw0 = ow * op.pStride;
                for (int kh = 0; kh < op.pSize; ++kh) {
                  const int ih = ih0 + kh;
                  if (ih >= H) break;
                  for (int kw = 0; kw < op.pSize; ++kw) {
                    const int iw = iw0 + kw;
                    if (iw >= Wd) break;
                    ++cnt;
                  }
                }
                if (!cnt) continue;
                const float share = gy / cnt;
                float* giC = gi + (static_cast<size_t>(ni) * C + oc) * inHW;
                for (int kh = 0; kh < op.pSize; ++kh) {
                  const int ih = ih0 + kh;
                  if (ih >= H) break;
                  float* giR = giC + static_cast<size_t>(ih) * Wd;
                  for (int kw = 0; kw < op.pSize; ++kw) {
                    const int iw = iw0 + kw;
                    if (iw >= Wd) break;
                    giR[iw] += share;
                  }
                }
              }
            }
          }
        }
        gcur = &op.dxin;
        break;
      }
      case K::Flatten: {
        op.dxin.resize(op.xin.n, op.xin.c, op.xin.h, op.xin.w);
        op.dxin.d = gcur->d; // same numbers, old shape
        gcur = &op.dxin;
        break;
      }
      case K::Dense: {
        const int N = op.xin.n, IN = op.inC, OUT = op.outC;
        op.dxin.resize(N, IN, 1, 1);
        parallelFor(static_cast<size_t>(OUT), 1, [&](size_t b, size_t e) {
          for (size_t oS = b; oS < e; ++oS) {
            const int o = static_cast<int>(oS);
            float* gwRow = op.gW.data() + static_cast<size_t>(o) * IN;
            for (int ni = 0; ni < N; ++ni) {
              const float* xs = op.xin.sample(ni);
              const float gy = gcur->sample(ni)[o];
              if (gy == 0.f) continue;
              op.gB[o] += gy;
              const float* wRow = op.W.data() + static_cast<size_t>(o) * IN;
              for (int q = 0; q < IN; ++q) gwRow[q] += gy * xs[q];
            }
          }
        });
        parallelFor(static_cast<size_t>(N), 4, [&](size_t b, size_t e) {
          for (size_t niS = b; niS < e; ++niS) {
            const int ni = static_cast<int>(niS);
            const float* xs = op.xin.sample(ni);
            const float* go = gcur->sample(ni);
            float* gi = op.dxin.sample(ni);
            for (int o = 0; o < OUT; ++o) {
              const float gy = go[o];
              if (gy == 0.f) continue;
              const float* wRow = op.W.data() + static_cast<size_t>(o) * IN;
              for (int q = 0; q < IN; ++q) gi[q] += gy * wRow[q];
            }
          }
        });
        gcur = &op.dxin;
        break;
      }
      case K::Dropout: {
        op.dxin.resize(op.xin.n, op.xin.c, op.xin.h, op.xin.w);
        const float* go = gcur->d.data();
        float* gi = op.dxin.d.data();
        if (!op.mask.empty()) {
          const float scale = 1.f / (1.f - op.rate);
          for (size_t j = 0; j < op.dxin.d.size(); ++j) gi[j] = op.mask[j] ? go[j] * scale : 0.f;
        } else {
          for (size_t j = 0; j < op.dxin.d.size(); ++j) gi[j] = go[j];
        }
        gcur = &op.dxin;
        break;
      }
      case K::BatchNorm: {
        const int N = op.xin.n, C = op.inC, H = op.inH, Wd = op.inW;
        const int hw = H * Wd;
        const int cnt = N * hw;
        op.dxin.resize(N, C, H, Wd);
        const float* go = gcur->d.data();
        const float* xh = op.xhat.data();
        float* gi = op.dxin.d.data();
        for (int ch = 0; ch < C; ++ch) {
          double sum1 = 0.0, sum2 = 0.0, dG = 0.0, dB = 0.0;
          for (int ni = 0; ni < N; ++ni) {
            const float* goC = go + (static_cast<size_t>(ni) * C + ch) * hw;
            const float* xhC = xh + (static_cast<size_t>(ni) * C + ch) * hw;
            for (int i = 0; i < hw; ++i) {
              const float dxh = goC[i] * op.gm[ch];
              sum1 += dxh;
              sum2 += static_cast<double>(dxh) * xhC[i];
              dG += static_cast<double>(goC[i]) * xhC[i];
              dB += goC[i];
            }
          }
          const double m1 = sum1 / cnt, m2 = sum2 / cnt;
          const float inv = op.invStd[ch];
          for (int ni = 0; ni < N; ++ni) {
            float* giC = gi + (static_cast<size_t>(ni) * C + ch) * hw;
            const float* xhC = xh + (static_cast<size_t>(ni) * C + ch) * hw;
            const float* goC = go + (static_cast<size_t>(ni) * C + ch) * hw;
            for (int i = 0; i < hw; ++i) {
              const float dxh = goC[i] * op.gm[ch];
              giC[i] = static_cast<float>((dxh - m1 - xhC[i] * m2) * inv);
            }
          }
          op.gGm[ch] += static_cast<float>(dG);
          op.gBt[ch] += static_cast<float>(dB);
        }
        gcur = &op.dxin;
        break;
      }
    }
  }
}

void updateStep(std::vector<Op>& ops, double lr, float momentum) {
  const float lrf = static_cast<float>(lr);
  auto sgd = [&](std::vector<float>& w, std::vector<float>& g, std::vector<float>& v) {
    for (size_t j = 0; j < w.size(); ++j) {
      if (g[j] == 0.f) continue;
      v[j] = momentum * v[j] + g[j];
      w[j] -= lrf * v[j];
      g[j] = 0.f;
    }
    // zero any untouched grads too (cheap: they were already 0)
  };
  for (Op& op : ops) {
    if (!op.hasWeights) continue;
    sgd(op.W, op.gW, op.vW);
    sgd(op.B, op.gB, op.vB);
    sgd(op.gm, op.gGm, op.vGm);
    sgd(op.bt, op.gBt, op.vBt);
  }
}

// Global gradient-norm clip: caps a runaway update without changing the
// direction of learning (one pass over the weight grads — negligible cost).
void clipGrads(std::vector<Op>& ops, double maxNorm) {
  if (!(maxNorm > 0.0)) return;
  double sum = 0.0;
  for (const Op& op : ops) {
    if (!op.hasWeights) continue;
    for (float g : op.gW) sum += static_cast<double>(g) * g;
    for (float g : op.gB) sum += static_cast<double>(g) * g;
    for (float g : op.gGm) sum += static_cast<double>(g) * g;
    for (float g : op.gBt) sum += static_cast<double>(g) * g;
  }
  const double norm = std::sqrt(sum);
  if (norm <= maxNorm || norm == 0.0) return;
  const float scale = static_cast<float>(maxNorm / norm);
  for (Op& op : ops) {
    if (!op.hasWeights) continue;
    for (float& g : op.gW) g *= scale;
    for (float& g : op.gB) g *= scale;
    for (float& g : op.gGm) g *= scale;
    for (float& g : op.gBt) g *= scale;
  }
}

void zeroGrads(std::vector<Op>& ops) {
  for (Op& op : ops) {
    std::fill(op.gW.begin(), op.gW.end(), 0.f);
    std::fill(op.gB.begin(), op.gB.end(), 0.f);
    std::fill(op.gGm.begin(), op.gGm.end(), 0.f);
    std::fill(op.gBt.begin(), op.gBt.end(), 0.f);
  }
}

long long countParams(const std::vector<Op>& ops) {
  long long n = 0;
  for (const Op& op : ops) {
    n += static_cast<long long>(op.W.size() + op.B.size() + op.gm.size() + op.bt.size());
  }
  return n;
}

Json fail(const std::string& reason) {
  Json r = Json::makeObj();
  r.set("ok", Json::of(false));
  r.set("reason", Json::of(reason));
  return r;
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
SynthData makeSynthData(int n, int c, int h, int w, long long seed) {
  SynthData data;
  data.n = n; data.c = c; data.h = h; data.w = w;
  data.x.assign(static_cast<size_t>(n) * c * h * w, 0.f);
  data.y.resize(n);
  Rng rng(static_cast<uint64_t>(seed));
  std::vector<float> base;
  for (int i = 0; i < n; ++i) {
    const int cls = i % 3;
    data.y[i] = cls;
    drawShapeBase(cls, h, w, rng, base);
    for (int ch = 0; ch < c; ++ch) {
      float* dst = data.x.data() + (static_cast<size_t>(i) * c + ch) * h * w;
      for (int j = 0; j < h * w; ++j) {
        const float v = base[j] + static_cast<float>(rng.gauss()) * 0.03f;
        dst[j] = std::min(1.f, std::max(0.f, v));
      }
    }
  }
  return data;
}

Json diagnoseTrainability(const Json& layers, long long inChannels, long long inputSize) {
  Json out = Json::makeObj();
  std::vector<Op> ops;
  std::string err;
  compileOps(layers, inChannels, inputSize, ops, err);
  Json unsupported = Json::makeArr();
  bool lastWeightedIsDense = false;
  const Op* last = nullptr;
  for (const Op& op : ops) {
    if (op.k == K::Unsupported) {
      Json u = Json::makeObj();
      u.set("index", Json::of(static_cast<long long>(op.idx)));
      u.set("type", Json::of(op.type));
      u.set("why", Json::of(op.why));
      unsupported.push(std::move(u));
    }
    if (op.k != K::Pass) last = &op;
  }
  if (last && last->k == K::Dense) lastWeightedIsDense = true;
  const bool ok = unsupported.size() == 0 && lastWeightedIsDense && !ops.empty();
  out.set("ok", Json::of(ok));
  out.set("unsupported", std::move(unsupported));
  if (!lastWeightedIsDense) {
    out.set("why", Json::of(ops.empty() ? "the canvas is empty"
                                        : "the last block must be a Dense layer — the demo needs class scores"));
  }
  return out;
}

std::string f3(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.3f", v);
  return buf;
}

// Normalised subset of a fetched dataset (N×C×H×W floats, labels as ints).
void fillFromNative(const NativeDataset& ds, const std::vector<unsigned char>& px,
                    const std::vector<unsigned char>& lb,
                    const std::vector<int>& idx, SynthData& out) {
  out.n = static_cast<int>(idx.size());
  out.c = static_cast<int>(ds.channels);
  out.h = out.w = static_cast<int>(ds.imageSize);
  out.classes = static_cast<int>(ds.classes);
  const size_t perSample = static_cast<size_t>(out.c) * out.h * out.w;
  const size_t plane = static_cast<size_t>(out.h) * out.w;
  out.x.assign(static_cast<size_t>(out.n) * perSample, 0.f);
  out.y.resize(out.n);
  for (int i = 0; i < out.n; ++i) {
    const int src = idx[static_cast<size_t>(i)];
    const unsigned char* raw = px.data() + perSample * static_cast<size_t>(src);
    float* dst = out.x.data() + static_cast<size_t>(i) * perSample;
    for (size_t j = 0; j < perSample; ++j) {
      const int ch = static_cast<int>(j / plane);
      float m = 0.f, sc = 1.f;
      if (static_cast<size_t>(ch) < ds.mean.size()) m = static_cast<float>(ds.mean[ch]);
      if (static_cast<size_t>(ch) < ds.stddev.size() && ds.stddev[ch] != 0.0)
        sc = static_cast<float>(ds.stddev[ch]);
      dst[j] = ((raw[j] / 255.f) - m) / sc;
    }
    out.y[i] = lb[static_cast<size_t>(src)];
  }
}

Json trainModel(const Json& req, TrainLog log) {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();

  const Json* layers = req.find("layers");
  if (!layers || !layers->isArr()) return fail("request needs a \"layers\" array");

  TrainOptions opt;
  auto clamp = [](long long v, long long lo, long long hi) { return std::max(lo, std::min(hi, v)); };
  opt.epochs = clamp(req.pyInt("epochs", opt.epochs), 1, 100);
  opt.samples = clamp(req.pyInt("samples", opt.samples), 1, 4000);
  opt.batch = clamp(req.pyInt("batch", opt.batch), 1, 256);
  const bool lrGiven = req.has("lr");
  opt.lr = req.num("lr", 0.0);
  if (!(opt.lr > 0.0) || opt.lr > 1.0) opt.lr = 0.0;
  opt.seed = req.pyInt("seed", opt.seed);
  double gradClip = req.num("gradClip", 5.0);

  // ---- dataset first: its shape decides what the graph must accept --------
  const std::string dsName = req.str("dataset"); // "" or "synthetic" → built-in shapes
  const bool realData = !dsName.empty() && dsName != "synthetic";
  long long inC = 1, inS = 28, classes = 3;
  SynthData train, val;
  std::string dsLabel, dsNote;
  long long trainSubset = 0, valSubset = 0, trainTotal = 0, valTotal = 0;

  if (!realData) {
    if (const Json* meta = req.find("meta")) {
      inC = meta->pyInt("in_channels", 1);
      inS = meta->pyInt("input_size", 28);
    }
    if (inC < 1 || inS < 8) return fail("input shape looks wrong (need in_channels >= 1, input_size >= 8)");
    dsLabel = "synthetic-shapes-v1 (circle / cross / square, generated on this CPU)";
    dsNote = "Honest label: this proves the engine trains end-to-end — it is not a benchmark on a real dataset.";
    train = makeSynthData(static_cast<int>(opt.samples), static_cast<int>(inC),
                          static_cast<int>(inS), static_cast<int>(inS), opt.seed);
    val = makeSynthData(120, static_cast<int>(inC),
                        static_cast<int>(inS), static_cast<int>(inS), opt.seed + 777);
    trainSubset = train.n; trainTotal = train.n;
    valSubset = val.n; valTotal = val.n;
  } else {
    if (dsName != "mnist" && dsName != "fashion" && dsName != "cifar10")
      return fail("unknown dataset '" + dsName + "' — use synthetic, mnist, fashion or cifar10");
    std::string root = req.str("dataDir");
    if (root.empty()) root = resolveDataRoot(".");
    NativeDataset nds;
    std::string reason;
    if (!loadNativeDataset(root, dsName, nds, reason))
      return fail("dataset '" + dsName + "': " + reason);
    inC = nds.channels;
    inS = nds.imageSize;
    classes = nds.classes;
    trainTotal = nds.trainCount;
    valTotal = nds.testCount;
    if (classes < 2) return fail("dataset declares fewer than 2 classes");
    if (nds.trainCount < 1 || nds.testCount < 1) return fail("dataset has no rows");

    Rng rng(static_cast<uint64_t>(opt.seed) + 424242ULL);
    std::vector<int> order(static_cast<size_t>(nds.trainCount));
    std::iota(order.begin(), order.end(), 0);
    struct ShufRng2 {
      Rng* r;
      using result_type = uint32_t;
      static constexpr result_type min() { return 0; }
      static constexpr result_type max() { return 0xFFFFFFFFu; }
      uint32_t operator()() { return static_cast<uint32_t>(r->next()); }
    };
    std::shuffle(order.begin(), order.end(), ShufRng2{&rng});
    trainSubset = std::min<long long>(opt.samples, nds.trainCount);
    order.resize(static_cast<size_t>(trainSubset));
    fillFromNative(nds, nds.trainX, nds.trainY, order, train);

    std::vector<int> vorder(static_cast<size_t>(nds.testCount));
    std::iota(vorder.begin(), vorder.end(), 0);
    std::shuffle(vorder.begin(), vorder.end(), ShufRng2{&rng});
    valSubset = std::min<long long>(500, nds.testCount);
    vorder.resize(static_cast<size_t>(valSubset));
    fillFromNative(nds, nds.testX, nds.testY, vorder, val);

    dsLabel = dsName + " — subset " + std::to_string(trainSubset) + "/" + std::to_string(trainTotal) +
              " train, " + std::to_string(valSubset) + "/" + std::to_string(valTotal) +
              " test (seeded); source: " + (nds.source.empty() ? "unknown" : nds.source);
    dsNote = "Honest label: a seeded subset run on CPU — not a full-dataset benchmark.";
  }

  // Default learning rate: real pixels are normalised to a wider range than
  // the synthetic shapes, so they want a gentler step unless the caller says
  // otherwise (measured on MNIST: 0.003 reaches ~90% in 3 subset epochs).
  if (!lrGiven) opt.lr = realData ? 0.003 : 0.01;
  if (opt.lr <= 0.0 || opt.lr > 1.0) opt.lr = realData ? 0.003 : 0.01;

  // ---- build + validate the graph against those dims -----------------------
  std::vector<Op> ops;
  std::string err;
  if (!compileOps(*layers, inC, inS, ops, err)) {
    Json r = fail(err);
    Json diag = diagnoseTrainability(*layers, inC, inS);
    if (const Json* u = diag.find("unsupported"); u && u->size() > 0) r.set("unsupported", *u);
    return r;
  }
  const Op* last = nullptr;
  for (const Op& op : ops) if (op.k != K::Pass) last = &op;
  if (!last || last->k != K::Dense)
    return fail("the last block must be a Dense layer — the native demo needs class scores");
  if (last->outC < classes)
    return fail("the final Dense has " + std::to_string(last->outC) + " units — dataset '" +
                (realData ? dsName : std::string("synthetic")) + "' has " + std::to_string(classes) +
                " classes (needs >= " + std::to_string(classes) + ")");

  initWeights(ops, opt.seed);
  const long long params = countParams(ops);
  if (log)
    log("training " + dsLabel + " — " + std::to_string(params) + " params, " +
        std::to_string(opt.epochs) + " epochs, batch " + std::to_string(opt.batch) +
        ", lr " + f3(opt.lr));

  Rng shuffleRng(static_cast<uint64_t>(opt.seed) + 12345ULL);
  struct ShufRng {                     // adapts our Rng to the URBG concept
    Rng* r;
    using result_type = uint32_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return 0xFFFFFFFFu; }
    uint32_t operator()() { return static_cast<uint32_t>(r->next()); }
  };
  std::vector<int> order(train.n);
  std::iota(order.begin(), order.end(), 0);

  Json history = Json::makeArr();
  Tensor batchIn, valIn;
  std::vector<int> batchY, valY;

  for (long long e = 1; e <= opt.epochs; ++e) {
    std::shuffle(order.begin(), order.end(), ShufRng{&shuffleRng});
    double lossSum = 0.0;
    int correct = 0, seen = 0;
    for (long long bs = 0; bs < train.n; bs += opt.batch) {
      const int bn = static_cast<int>(std::min(opt.batch, static_cast<long long>(train.n) - bs));
      batchIn.resize(bn, train.c, train.h, train.w);
      batchY.resize(bn);
      for (int j = 0; j < bn; ++j) {
        const int src = order[static_cast<size_t>(bs) + j];
        const float* srow = train.x.data() + static_cast<size_t>(src) * train.c * train.h * train.w;
        float* drow = batchIn.sample(j);
        std::copy(srow, srow + static_cast<size_t>(train.c) * train.h * train.w, drow);
        batchY[j] = train.y[src];
      }
      zeroGrads(ops);
      const Tensor* logits = forwardOps(ops, batchIn, true, &shuffleRng);
      if (!logits || logits->n != bn) return fail("internal: no logits produced");
      LossOut lo = softmaxCE(*logits, batchY);
      backwardOps(ops, lo.grad);
      clipGrads(ops, gradClip);
      updateStep(ops, opt.lr, 0.9f);
      lossSum += lo.loss * bn;
      correct += static_cast<int>(lo.acc * bn + 0.5f);
      seen += bn;
    }
    // held-back validation (eval mode: running stats, dropout off)
    valIn.resize(val.n, val.c, val.h, val.w);
    valY = val.y;
    std::copy(val.x.begin(), val.x.end(), valIn.d.begin());
    const Tensor* vlogits = forwardOps(ops, valIn, false, nullptr);
    LossOut vlo = softmaxCE(*vlogits, valY);

    const double eLoss = lossSum / std::max(1, seen);
    const double eAcc = static_cast<double>(correct) / std::max(1, seen);
    Json rec = Json::makeObj();
    rec.set("epoch", Json::of(e));
    rec.set("loss", Json::of(eLoss));
    rec.set("acc", Json::of(eAcc));
    rec.set("valLoss", Json::of(vlo.loss));
    rec.set("valAcc", Json::of(vlo.acc));
    history.push(std::move(rec));
    if (log)
      log("epoch " + std::to_string(e) + "/" + std::to_string(opt.epochs) + "  loss " + f3(eLoss) +
          "  acc " + f3(eAcc) + "  |  val loss " + f3(vlo.loss) + "  val acc " + f3(vlo.acc));
  }

  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  Json out = Json::makeObj();
  out.set("ok", Json::of(true));
  out.set("history", std::move(history));
  out.set("params", Json::of(params));
  out.set("epochs", Json::of(opt.epochs));
  out.set("seconds", Json::of(secs));
  out.set("dataset", Json::of(dsLabel));
  out.set("classes", Json::of(classes));
  out.set("trainSubset", Json::of(trainSubset));
  out.set("valSubset", Json::of(valSubset));
  out.set("note", Json::of(dsNote));
  if (log) log("done in " + f3(secs) + "s");
  return out;
}

} // namespace cnnbuddy
