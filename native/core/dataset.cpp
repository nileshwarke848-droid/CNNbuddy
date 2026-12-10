#include "dataset.hpp"

#include <cstdio>
#include <fstream>
#include <sys/stat.h>

namespace cnnbuddy {
namespace {

const char* KNOWN[] = {"mnist", "fashion", "cifar10"};
const char* PRETTY[] = {"MNIST digits", "Fashion-MNIST", "CIFAR-10"};

bool fileExists(const std::string& p) {
  struct stat st{};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
bool dirExists(const std::string& p) {
  struct stat st{};
  return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
long long fileSize(const std::string& p) {
  struct stat st{};
  if (::stat(p.c_str(), &st) != 0) return -1;
  return static_cast<long long>(st.st_size);
}
bool readFile(const std::string& p, std::vector<unsigned char>& out, std::string& err) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { err = "cannot open " + p; return false; }
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  f.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(n));
  if (n > 0) f.read(reinterpret_cast<char*>(out.data()), n);
  if (!f) { err = "short read on " + p; return false; }
  return true;
}

} // namespace

std::string resolveDataRoot(const std::string& startDir) {
  if (const char* env = std::getenv("CNNBUDDY_DATA_DIR"); env && *env) return env;
  std::string dir = startDir.empty() ? "." : startDir;
  for (int depth = 0; depth < 6; ++depth) {
    if (dirExists(dir + "/data")) return dir + "/data";
    const auto slash = dir.find_last_of('/');
    if (slash == std::string::npos) break;
    dir = (slash == 0) ? "/" : dir.substr(0, slash);
  }
  return "data";
}

bool datasetAvailable(const std::string& root, const std::string& name, std::string* whyNot) {
  const std::string base = root + "/native/" + name;
  auto fail = [&](const std::string& why) {
    if (whyNot) *whyNot = why;
    return false;
  };
  if (!dirExists(base)) return fail("not fetched yet — run ./install.sh (or python3 native/tools/fetch_datasets.py)");
  if (!fileExists(base + "/meta.json")) return fail("meta.json missing");
  Json meta;
  try {
    std::ifstream f(base + "/meta.json");
    std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    meta = Json::parse(all);
  } catch (const std::exception& e) {
    return fail(std::string("meta.json unreadable: ") + e.what());
  }
  const long long h = meta.pyInt("image_size", 0), c = meta.pyInt("channels", 0);
  const long long tr = meta.pyInt("train_count", 0), te = meta.pyInt("test_count", 0);
  if (h <= 0 || c <= 0 || tr <= 0 || te <= 0) return fail("meta.json declares nothing trainable");
  const long long needTr = tr * c * h * h, needTe = te * c * h * h;
  if (fileSize(base + "/train_x.bin") != needTr) return fail("train_x.bin size does not match meta.json");
  if (fileSize(base + "/train_y.bin") != tr) return fail("train_y.bin size does not match meta.json");
  if (fileSize(base + "/test_x.bin") != needTe) return fail("test_x.bin size does not match meta.json");
  if (fileSize(base + "/test_y.bin") != te) return fail("test_y.bin size does not match meta.json");
  if (whyNot) whyNot->clear();
  return true;
}

bool loadNativeDataset(const std::string& root, const std::string& name, NativeDataset& out, std::string& reason) {
  std::string avail;
  if (!datasetAvailable(root, name, &avail)) { reason = avail; return false; }
  const std::string base = root + "/native/" + name;
  try {
    std::ifstream f(base + "/meta.json");
    std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json meta = Json::parse(all);
    out.name = meta.str("name", name);
    out.source = meta.str("source");
    out.classes = meta.pyInt("classes", 10);
    out.channels = meta.pyInt("channels", 1);
    out.imageSize = meta.pyInt("image_size", 28);
    out.trainCount = meta.pyInt("train_count", 0);
    out.testCount = meta.pyInt("test_count", 0);
    out.mean.clear();
    out.stddev.clear();
    if (const Json* m = meta.find("mean"); m && m->isArr())
      for (size_t i = 0; i < m->size(); ++i) out.mean.push_back(m->at(i).asDouble());
    if (const Json* s = meta.find("std"); s && s->isArr())
      for (size_t i = 0; i < s->size(); ++i) out.stddev.push_back(s->at(i).asDouble());
  } catch (const std::exception& e) {
    reason = std::string("meta.json parse error: ") + e.what();
    return false;
  }
  std::string err;
  if (!readFile(base + "/train_x.bin", out.trainX, err) ||
      !readFile(base + "/train_y.bin", out.trainY, err) ||
      !readFile(base + "/test_x.bin", out.testX, err) ||
      !readFile(base + "/test_y.bin", out.testY, err)) {
    reason = err;
    return false;
  }
  out.loaded = true;
  return true;
}

Json listDatasets(const std::string& root) {
  Json r = Json::makeObj();
  r.set("ok", Json::of(true));
  Json arr = Json::makeArr();
  {
    Json syn = Json::makeObj();
    syn.set("id", Json::of("synthetic"));
    syn.set("name", Json::of("Built-in shapes (circle / cross / square)"));
    syn.set("available", Json::of(true));
    syn.set("classes", Json::of(3));
    syn.set("channels", Json::of(1));
    syn.set("imageSize", Json::of(28));
    syn.set("note", Json::of("generated on this CPU — offline, instant, honest smoke test"));
    arr.push(std::move(syn));
  }
  for (size_t i = 0; i < sizeof(KNOWN) / sizeof(KNOWN[0]); ++i) {
    Json d = Json::makeObj();
    d.set("id", Json::of(KNOWN[i]));
    d.set("name", Json::of(PRETTY[i]));
    std::string why;
    const bool ok = datasetAvailable(root, KNOWN[i], &why);
    d.set("available", Json::of(ok));
    if (ok) {
      Json meta;
      try {
        std::ifstream f(root + "/native/" + KNOWN[i] + "/meta.json");
        std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        meta = Json::parse(all);
        d.set("classes", Json::of(meta.pyInt("classes", 10)));
        d.set("channels", Json::of(meta.pyInt("channels", 1)));
        d.set("imageSize", Json::of(meta.pyInt("image_size", 28)));
        d.set("trainCount", Json::of(meta.pyInt("train_count", 0)));
        d.set("testCount", Json::of(meta.pyInt("test_count", 0)));
        d.set("source", Json::of(meta.str("source")));
      } catch (...) {
        d.set("available", Json::of(false));
        d.set("why", Json::of("meta.json unreadable"));
      }
    } else {
      d.set("why", Json::of(why));
    }
    arr.push(std::move(d));
  }
  r.set("datasets", std::move(arr));
  r.set("root", Json::of(root));
  return r;
}

} // namespace cnnbuddy
