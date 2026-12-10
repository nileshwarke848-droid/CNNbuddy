// CNNbuddy native core — unit tests (no framework; `make test` runs this).
// Covers: JSON, shape simulator (incl. parity-critical quirks), parameter
// counting, export honesty, and a real training smoke test (loss must drop).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#include "engine.hpp"
#include "export_py.hpp"
#include "shapes.hpp"
#include "trainer.hpp"

namespace {
int failures = 0;
int checks = 0;

void expect(bool cond, const std::string& what) {
  ++checks;
  if (!cond) {
    ++failures;
    std::printf("  FAIL %s\n", what.c_str());
  }
}

cnnbuddy::Json J(const std::string& s) { return cnnbuddy::Json::parse(s); }

const char* STARTER =
    R"([{"type":"conv2d","label":"Conv2D","params":{"filters":32,"kernel":3,"stride":1,"padding":1}},
        {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
        {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
        {"type":"conv2d","label":"Conv2D","params":{"filters":64,"kernel":3,"stride":1,"padding":1}},
        {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
        {"type":"maxpool","label":"MaxPool","params":{"size":2,"stride":2}},
        {"type":"flatten","label":"Flatten","params":{}},
        {"type":"dense","label":"Dense","params":{"units":128}},
        {"type":"dropout","label":"Dropout","params":{"rate":0.3}},
        {"type":"dense","label":"Dense","params":{"units":10}}])";

cnnbuddy::Json runEngineWithLog(const cnnbuddy::Json& req, int& logLines) {
  return cnnbuddy::runEngine(req, [&](const std::string&) { ++logLines; });
}
} // namespace

int main() {
  using cnnbuddy::Json;

  // --- JSON roundtrip ------------------------------------------------------
  {
    Json v = J(R"({"a":1,"b":[true,"x\n",2.5],"c":{"d":null}})");
    expect(v.pyInt("a", -1) == 1, "json int");
    expect(v.find("b")->at(1).str() == "x\n", "json string escape");
    expect(v.find("b")->at(2).asDouble() == 2.5, "json real");
    Json back = J(v.dump());
    expect(back.dump() == v.dump(), "json roundtrip stable");
  }

  // --- shape simulator: the starter chain ----------------------------------
  {
    Json layers = J(STARTER);
    Json recs = cnnbuddy::simulateShapes(layers, 1, 28);
    expect(recs.size() == 10, "starter: 10 records");
    // assertions use × (U+00D7 = UTF-8 C3 B7):
    const std::string x = "\xC3\x97";
    expect(recs.at(0).str("outShape") == "28" + x + "28" + x + "32", "conv1 → 28×28×32");
    expect(recs.at(2).str("outShape") == "14" + x + "14" + x + "32", "pool → 14×14×32");
    expect(recs.at(3).str("outShape") == "14" + x + "14" + x + "64", "conv2 → 14×14×64");
    expect(recs.at(5).str("outShape") == "7" + x + "7" + x + "64", "pool2 → 7×7×64");
    expect(recs.at(6).str("outShape") == "3136", "flatten → 3136");
    expect(recs.at(7).str("inShape") == "3136" && recs.at(7).str("outShape") == "128", "dense128");
    expect(recs.at(9).str("outShape") == "10", "final dense 10");
    expect(recs.at(1).str("inShape") == recs.at(1).str("outShape"), "relu keeps shape");
  }

  // --- shape simulator: pixelshuffle refusal string (parity case) ----------
  {
    Json layers = J(R"([{"type":"conv2d","label":"Conv2D","params":{"filters":6,"kernel":3,"stride":1,"padding":1}},
        {"type":"pixelshuffle","label":"Pixel Shuffle","params":{"scale":2}},
        {"type":"dense","label":"Dense","params":{"units":10}}])");
    Json recs = cnnbuddy::simulateShapes(layers, 3, 32);
    expect(recs.at(1).str("outShape") == "needs a divisible channel count", "pixelshuffle honest error");
    const std::string xx = "\xC3\x97";
    expect(recs.at(1).str("inShape") == "32" + xx + "32" + xx + "6", "pixelshuffle input shape");
  }

  // --- markers are display-only --------------------------------------------
  {
    Json layers = J(R"([{"type":"start","label":"Start","params":{}},
        {"type":"note","label":"Note","params":{"text":"hi"}},
        {"type":"dense","label":"Dense","params":{"units":10}}])");
    Json recs = cnnbuddy::simulateShapes(layers, 1, 28);
    expect(recs.at(0).str("inShape") == "\xC2\xB7", "start marker ·");
    expect(recs.at(2).str("outShape") == "10", "dense after markers");
  }

  // --- finalLinearSize + params --------------------------------------------
  {
    Json layers = J(STARTER);
    expect(cnnbuddy::finalLinearSize(layers, 1, 28) == 10, "final linear size 10");
    // conv1: 1*3*3*32+32 = 320; conv2: 32*3*3*64+64 = 18496;
    // dense1: 3136*128+128 = 401536; dense2: 128*10+10 = 1290 → 421642
    const long long p = cnnbuddy::estimateParams(layers, 1, 28);
    expect(p == 320 + 18496 + 401536 + 1290, "starter params arithmetic");
  }

  // --- dataset meta mirrors shared/dataset_meta.json ------------------------
  {
    cnnbuddy::DatasetMeta m = cnnbuddy::datasetMeta("cifar10");
    expect(m.inChannels == 3 && m.inputSize == 32 && m.numClasses == 10, "cifar10 meta");
    m = cnnbuddy::datasetMeta("fashion");
    expect(m.inChannels == 1 && m.inputSize == 28, "fashion meta");
  }

  // --- export: starter emits real torch code --------------------------------
  {
    Json layers = J(STARTER);
    Json out = cnnbuddy::exportPyTorch(layers, 1, 28, "mnist-style input");
    expect(out.getBool("ok"), "starter export ok");
    const std::string code = out.str("code");
    expect(code.find("nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)") != std::string::npos,
           "export conv line");
    expect(code.find("nn.Linear(3136, 128)") != std::string::npos, "export dense line");
    expect(code.find("nn.MaxPool2d(kernel_size=2, stride=2)") != std::string::npos, "export pool line");
    expect(code.find("nn.Dropout(p=0.3)") != std::string::npos, "export dropout line");
    expect(code.find("class CNNbuddyModel(nn.Module)") != std::string::npos, "export class");
  }

  // --- export: branching blocks are refused BY NAME -------------------------
  {
    Json layers = J(R"([{"type":"conv2d","label":"Conv2D","params":{"filters":16,"kernel":3,"stride":1,"padding":1}},
        {"type":"resblock","label":"Residual Block","params":{"filters":32,"stride":1}},
        {"type":"dense","label":"Dense","params":{"units":10}}])");
    Json out = cnnbuddy::exportPyTorch(layers, 1, 28, "mnist-style input");
    expect(!out.getBool("ok"), "resblock export refused");
    bool named = false;
    if (const Json* b = out.find("blocking")) {
      for (size_t i = 0; i < b->size(); ++i) if (b->at(i).str() == "resblock") named = true;
    }
    expect(named, "refusal names resblock");
    expect(out.str("reason").find("resblock") != std::string::npos, "refusal reason contains name");
  }

  // --- export: gap directly before dense inserts an implicit flatten --------
  {
    Json layers = J(R"([{"type":"conv2d","label":"Conv2D","params":{"filters":8,"kernel":3,"stride":1,"padding":1}},
        {"type":"gap","label":"Global Avg Pool","params":{}},
        {"type":"dense","label":"Dense","params":{"units":10}}])");
    Json out = cnnbuddy::exportPyTorch(layers, 1, 28, "mnist-style input");
    expect(out.getBool("ok"), "gap export ok");
    const std::string code = out.str("code");
    expect(code.find("nn.AdaptiveAvgPool2d((1, 1))") != std::string::npos, "gap export line");
    expect(code.find("nn.Flatten()") != std::string::npos, "implicit flatten after gap");
    expect(code.find("nn.Linear(8, 10)") != std::string::npos, "dense after gap sees 8");
  }

  // --- diagnose: shapes-only layers are reported by name ---------------------
  {
    Json layers = J(R"([{"type":"flatten","label":"Flatten","params":{}},
        {"type":"dense","label":"Dense","params":{"units":32}},
        {"type":"groupnorm","label":"GroupNorm","params":{"groups":4}},
        {"type":"dense","label":"Dense","params":{"units":10}}])");
    Json diag = cnnbuddy::diagnoseTrainability(layers, 1, 28);
    expect(!diag.getBool("ok"), "groupnorm not trainable in v1");
    const Json* u = diag.find("unsupported");
    expect(u && u->size() == 1, "one unsupported block");
    if (u && u->size() == 1) expect(u->at(0).str("type") == "groupnorm", "names groupnorm");
  }

  // --- train: loss must drop on the synthetic set ---------------------------
  {
    Json req = J(std::string(R"({"op":"train","layers":)") + STARTER +
                 R"(,"meta":{"in_channels":1,"input_size":28},
                    "epochs":5,"samples":240,"batch":32,"lr":0.01,"seed":7})");
    Json out = cnnbuddy::runEngine(req);
    expect(out.getBool("ok"), std::string("train ok: ") + out.str("reason"));
    if (out.getBool("ok")) {
      const Json* hist = out.find("history");
      expect(hist && hist->size() == 5, "five epochs");
      if (hist && hist->size() == 5) {
        const double first = hist->at(0).num("loss", 99);
        const double last = hist->at(4).num("loss", 99);
        const double acc = hist->at(4).num("acc", 0);
        expect(last < first * 0.7, "loss drops by >30% (first=" + std::to_string(first) +
                                      " last=" + std::to_string(last) + ")");
        expect(acc > 0.6, "final train acc > 0.6 (got " + std::to_string(acc) + ")");
      }
      expect(out.pyInt("params", -1) == 320 + 18496 + 401536 + 1290,
             "trainer param count matches the estimate");
    }
  }

  // --- train: MLP preset trains too -----------------------------------------
  {
    Json layers = J(R"([{"type":"flatten","label":"Flatten","params":{}},
        {"type":"dense","label":"Dense","params":{"units":64}},
        {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
        {"type":"dense","label":"Dense","params":{"units":3}}])");
    Json req = Json::makeObj();
    req.set("op", Json::of("train"));
    req.set("layers", layers);
    Json meta = Json::makeObj();
    meta.set("in_channels", Json::of(1));
    meta.set("input_size", Json::of(28));
    req.set("meta", meta);
    req.set("epochs", Json::of(4));
    req.set("samples", Json::of(180));
    req.set("lr", Json::of(0.05));
    Json out = cnnbuddy::runEngine(req);
    expect(out.getBool("ok"), std::string("mlp train ok: ") + out.str("reason"));
    if (out.getBool("ok")) {
      const Json* hist = out.find("history");
      if (hist && hist->size() == 4)
        expect(hist->at(3).num("loss", 9) < hist->at(0).num("loss", 0), "mlp loss drops");
    }
  }

  // --- train: honest refusals ------------------------------------------------
  {
    Json layers = J(R"([{"type":"resblock","label":"Residual Block","params":{"filters":8,"stride":1}},
        {"type":"dense","label":"Dense","params":{"units":10}}])");
    Json req = Json::makeObj();
    req.set("op", Json::of("train"));
    req.set("layers", layers);
    Json out = cnnbuddy::runEngine(req);
    expect(!out.getBool("ok"), "resblock training refused");
    expect(out.str("reason").find("resblock") != std::string::npos, "refusal names resblock");
    const Json* u = out.find("unsupported");
    expect(u && u->size() == 1, "structured unsupported list attached");
  }

  // --- check op ----------------------------------------------------------------
  {
    Json req = J(std::string(R"({"op":"check","layers":)") + STARTER +
                 R"(,"meta":{"in_channels":1,"input_size":28}})");
    Json out = cnnbuddy::runEngine(req);
    expect(out.getBool("ok") && out.getBool("builds"), "check builds starter");
    expect(out.getBool("exports"), "check: starter exports");
    const Json* tr = out.find("trainability");
    expect(tr && tr->getBool("trains"), "check: starter trains");
  }

  // --- presets op --------------------------------------------------------------
  {
    Json req = Json::makeObj();
    req.set("op", Json::of("presets"));
    Json out = cnnbuddy::runEngine(req);
    expect(out.getBool("ok"), "presets ok");
    const Json* arr = out.find("presets");
    expect(arr && arr->size() >= 8, "at least 8 presets");
    if (arr) {
      bool starterTrains = false, resnetBlocked = false, resnetNotExport = false;
      for (size_t i = 0; i < arr->size(); ++i) {
        const Json& p = arr->at(i);
        if (p.str("id") == "starter_cnn") starterTrains = p.getBool("trains") && p.getBool("exports");
        if (p.str("id") == "resnet_mini") {
          resnetBlocked = !p.getBool("trains");
          resnetNotExport = !p.getBool("exports");
        }
      }
      expect(starterTrains, "starter preset trains+exports");
      expect(resnetBlocked && resnetNotExport, "resnet preset honestly flagged");
    }
  }


  // --- real-dataset path: fixture on disk, fetched-layout contract ----------
  {
    char tmpl[] = "/tmp/cnnbuddy-fixture-XXXXXX";
    const char* tmp = mkdtemp(tmpl);
    expect(tmp != nullptr, "mkdtemp fixture");
    if (tmp) {
      const std::string root = tmp;
      ::mkdir((root + "/native").c_str(), 0755);
      ::mkdir((root + "/native/mnist").c_str(), 0755);
      const std::string base = root + "/native/mnist";
      {
        std::ofstream m(base + "/meta.json");
        m << R"({"name":"mnist","classes":10,"channels":1,"image_size":8,
                 "train_count":64,"test_count":32,"mean":[0.5],"std":[0.5],
                 "source":"fixture://test"})";
      }
      { // deterministic pixels + labels i%10
        std::ofstream x(base + "/train_x.bin", std::ios::binary);
        for (int i = 0; i < 64 * 64; ++i) x.put(static_cast<char>(i % 251));
        std::ofstream y(base + "/train_y.bin", std::ios::binary);
        for (int i = 0; i < 64; ++i) y.put(static_cast<char>(i % 10));
        std::ofstream tx(base + "/test_x.bin", std::ios::binary);
        for (int i = 0; i < 32 * 64; ++i) tx.put(static_cast<char>((i * 7) % 253));
        std::ofstream ty(base + "/test_y.bin", std::ios::binary);
        for (int i = 0; i < 32; ++i) ty.put(static_cast<char>(i % 10));
      }
      Json layers = J(R"([{"type":"flatten","label":"Flatten","params":{}},
          {"type":"dense","label":"Dense","params":{"units":32}},
          {"type":"activation","label":"ReLU","params":{"kind":"relu"}},
          {"type":"dense","label":"Dense","params":{"units":10}}])");
      Json req = Json::makeObj();
      req.set("op", Json::of("train"));
      req.set("layers", layers);
      req.set("dataset", Json::of("mnist"));
      req.set("dataDir", Json::of(root));
      req.set("epochs", Json::of(2));
      req.set("samples", Json::of(48));
      req.set("lr", Json::of(0.05));
      int logLines = 0;
      Json out = runEngineWithLog(req, logLines);
      expect(out.getBool("ok"), std::string("fixture train ok: ") + out.str("reason"));
      expect(out.str("dataset").find("mnist") != std::string::npos, "dataset label says mnist");
      expect(logLines >= 3, "progress log lines emitted");
      expect(out.pyInt("classes", 0) == 10, "fixture classes = 10");

      // datasets op sees the fixture
      Json dr = Json::makeObj();
      dr.set("op", Json::of("datasets"));
      dr.set("dataDir", Json::of(root));
      Json dl = runEngine(dr);
      bool mnistOk = false;
      if (const Json* arr = dl.find("datasets")) {
        for (size_t i = 0; i < arr->size(); ++i) {
          const Json& d = arr->at(i);
          if (d.str("id") == "mnist") mnistOk = d.getBool("available");
        }
      }
      expect(mnistOk, "datasets op reports fixture mnist available");

      // missing dataset fails with a fetch hint
      Json miss = Json::makeObj();
      miss.set("op", Json::of("train"));
      miss.set("layers", layers);
      miss.set("dataset", Json::of("cifar10"));
      miss.set("dataDir", Json::of(root));
      Json mo = runEngine(miss);
      expect(!mo.getBool("ok"), "missing dataset refused");
      expect(mo.str("reason").find("fetch") != std::string::npos ||
             mo.str("reason").find("install") != std::string::npos,
             "missing-dataset reason mentions fetching");
    }
  }

  if (failures) {
    std::printf("\n%d/%d checks FAILED\n", failures, checks);
    return 1;
  }
  std::printf("all %d checks passed\n", checks);
  return 0;
}
