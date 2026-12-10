// ---------------------------------------------------------------------------
// CNNbuddy native window — entry point.
//
//   cnnbuddy-window                 open the X11 window (needs DISPLAY)
//   cnnbuddy-window --selftest      render the UI headless to a PNG
//                                   (--out path.png, default native/build/selftest.png)
//
// The window links the engine objects directly — same language, no subprocess,
// no Python, no Node. Train runs on a worker thread and streams epoch lines
// into the log through the engine's TrainLog callback.
// ---------------------------------------------------------------------------
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/select.h>
#include <sys/time.h>
#include <thread>

#include "../core/dataset.hpp"
#include "../core/engine.hpp"
#include "../core/export_py.hpp"
#include "../core/shapes.hpp"
#include "canvas.hpp"
#include "ui.hpp"
#ifndef CNNBUDDY_HEADLESS_ONLY
#include "x11_min.hpp"
#endif

namespace bb = cnnbuddy;
using cnnbuddy::Json;

namespace {

// Walk up from the executable to find the repo (marker: shared/dataset_meta.json).
std::string findRepoRoot(const char* argv0) {
  char buf[4096];
  std::string dir = ".";
  if (argv0 && *argv0) {
    if (realpath(argv0, buf)) dir = buf;
  }
  for (int up = 0; up < 7; ++up) {
    std::ifstream probe(dir + "/shared/dataset_meta.json");
    if (probe.good()) return dir;
    const auto slash = dir.find_last_of('/');
    if (slash == std::string::npos) break;
    dir = (slash == 0) ? "/" : dir.substr(0, slash);
  }
  return "";
}

void ensureDataEnv(const char* argv0) {
  if (std::getenv("CNNBUDDY_DATA_DIR") && *std::getenv("CNNBUDDY_DATA_DIR")) return;
  const std::string root = findRepoRoot(argv0);
  if (!root.empty()) setenv("CNNBUDDY_DATA_DIR", (root + "/data").c_str(), 0);
}

Json layersToJson(const std::vector<bb::ui::Layer>& layers) {
  Json arr = Json::makeArr();
  for (const auto& l : layers) {
    Json o = Json::makeObj();
    o.set("type", Json::of(l.type));
    o.set("label", Json::of(l.label));
    o.set("params", l.params);
    arr.push(std::move(o));
  }
  return arr;
}

void refreshSim(bb::ui::State& s) {
  const bb::DatasetMeta m = bb::datasetMeta(s.dataset == "synthetic" ? "mnist" : s.dataset);
  const Json layers = layersToJson(s.layers);
  s.records = bb::simulateShapes(layers, m.inChannels, m.inputSize);
  s.params = bb::estimateParams(layers, m.inChannels, m.inputSize);
}

void loadEngineFacts(bb::ui::State& s) {
  Json req = Json::makeObj();
  req.set("op", Json::of("datasets"));
  s.datasets = bb::runEngine(req);
  req = Json::makeObj();
  req.set("op", Json::of("presets"));
  Json p = bb::runEngine(req);
  if (const Json* arr = p.find("presets")) s.presets = *arr;
}

std::string engineRun(bb::ui::State& s, const std::string& action) {
  const Json layers = layersToJson(s.layers);
  const bb::DatasetMeta m = bb::datasetMeta(s.dataset == "synthetic" ? "mnist" : s.dataset);
  Json req = Json::makeObj();
  req.set("layers", layers);
  Json meta = Json::makeObj();
  meta.set("in_channels", Json::of(m.inChannels));
  meta.set("input_size", Json::of(m.inputSize));
  req.set("meta", meta);

  if (action == "check") {
    req.set("op", Json::of("check"));
    Json r = bb::runEngine(req);
    std::string status;
    if (r.getBool("builds")) {
      status = "check: builds ok, ~" + std::to_string(r.pyInt("params", 0)) + " params";
      const Json* tr = r.find("trainability");
      status += (tr && tr->getBool("trains")) ? ", trains here" : ", shapes only";
      status += r.getBool("exports") ? ", exports" : ", export blocked";
      s.pushLog("[check] " + status);
      if (!r.getBool("exports")) {
        if (const Json* w = r.find("exportWhy")) s.pushLog("[check] " + w->str());
      }
      if (tr && !tr->getBool("trains")) {
        bool any = false;
        if (const Json* u = tr->find("unsupported"); u && u->isArr())
          for (size_t i = 0; i < u->size(); ++i) {
            any = true;
            s.pushLog("[check] not trainable in native v1: " + u->at(i).str("type") +
                      " - " + u->at(i).str("why"));
          }
        if (!any) s.pushLog("[check] " + tr->str("why"));
      }
    } else {
      status = "check failed: " + r.str("problem");
      s.pushLog("[check] " + status);
    }
    return status;
  }

  if (action == "export") {
    req.set("op", Json::of("export"));
    req.set("dataset", Json::of(s.dataset == "synthetic" ? "mnist-style input" : s.dataset));
    Json r = bb::runEngine(req);
    if (!r.getBool("ok")) {
      s.pushLog("[export] " + r.str("reason"));
      return "export refused";
    }
    // Written next to the binary — same language, same honesty rules.
    std::string outPath = "export.py";
    if (const char* env = std::getenv("CNNBUDDY_BUILD_DIR"); env && *env) outPath = std::string(env) + "/export.py";
    std::ofstream f(outPath);
    if (!f) {
      s.pushLog("[export] cannot write " + outPath);
      return "export failed";
    }
    f << r.str("code");
    f.close();
    s.pushLog("[export] wrote " + outPath + " (" + std::to_string(r.str("code").size()) +
              " bytes, PyTorch, architecture only)");
    // preview the head of the code in the log
    std::string code = r.str("code");
    int shown = 0;
    size_t pos = 0;
    while (shown < 8 && pos < code.size()) {
      const size_t nl = code.find('\n', pos);
      s.pushLog("  | " + code.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos));
      pos = nl == std::string::npos ? code.size() : nl + 1;
      ++shown;
    }
    s.pushLog("[export] scroll the log for the first lines; full file: " + outPath);
    return "exported to " + outPath;
  }
  return "";
}

void startTrain(bb::ui::State& s, std::atomic<bool>& running) {
  if (s.busy) return;
  {
    std::lock_guard<std::mutex> g(s.mu);
    s.busy = true;
    s.status = "training on " + s.dataset;
    s.logScroll = 0;
  }
  const Json layers = layersToJson(s.layers);
  const std::string dataset = s.dataset;
  const int epochs = s.epochs, samples = s.samples;
  std::thread([&, layers, dataset, epochs, samples] {
    Json req = Json::makeObj();
    req.set("op", Json::of("train"));
    req.set("layers", layers);
    if (dataset != "synthetic") req.set("dataset", Json::of(dataset));
    else {
      const bb::DatasetMeta m = bb::datasetMeta("mnist");
      Json meta = Json::makeObj();
      meta.set("in_channels", Json::of(m.inChannels));
      meta.set("input_size", Json::of(m.inputSize));
      req.set("meta", meta);
    }
    req.set("epochs", Json::of(epochs));
    req.set("samples", Json::of(samples));
    Json r = bb::runEngine(req, [&](const std::string& line) { s.pushLog(line); });
    std::lock_guard<std::mutex> g(s.mu);
    if (r.getBool("ok")) {
      const Json* h = r.find("history");
      std::string last = "done";
      if (h && h->size() > 0) {
        const Json& e = h->at(h->size() - 1);
        char buf[96];
        std::snprintf(buf, sizeof buf, "final val acc %.1f%% (%.1fs)",
                      e.num("valAcc", 0) * 100.0, r.num("seconds", 0));
        last = buf;
      }
      s.status = last;
    } else {
      s.status = "train failed";
      s.pushLog("[train] " + r.str("reason"));
    }
    s.busy = false;
  }).detach();
}

int runSelftest(const char* outPath) {
  bb::ui::State s;
  loadEngineFacts(s);
  // Populate a representative state: preset canvas + real log lines + settings.
  bb::ui::applyAction(s, "preset:starter_cnn");
  s.dataset = "mnist";
  s.selected = 2;
  s.epochs = 3;
  s.samples = 1000;
  refreshSim(s);
  {
    std::lock_guard<std::mutex> g(s.mu);
    s.status = "selftest render (headless)";
    s.log.push_back("[selftest] this PNG is drawn by the same code as the real window");
    s.log.push_back("[selftest] training mnist - subset 1000/60000 train, 500/10000 test");
    s.log.push_back("[selftest] epoch 1/3  loss 2.310  acc 0.412  |  val loss 0.610  val acc 0.730");
    s.log.push_back("[selftest] epoch 2/3  loss 0.980  acc 0.760  |  val loss 0.480  val acc 0.810");
    s.log.push_back("[selftest] epoch 3/3  loss 0.740  acc 0.820  |  val loss 0.400  val acc 0.870");
    s.log.push_back("[selftest] done in 19.0s");
    s.log.push_back("[selftest] click Check / Train / Export in the real window");
  }
  bb::MemoryCanvas canvas(1280, 800);
  bb::ui::render(canvas, s);
  if (!canvas.savePng(outPath)) {
    std::fprintf(stderr, "selftest: cannot write %s\n", outPath);
    return 1;
  }
  std::printf("selftest: wrote %s (%zu blocks, %zu hits, %zu log lines)\n", outPath,
              s.layers.size(), s.hits.size(), s.log.size());
  return 0;
}

#ifdef CNNBUDDY_HEADLESS_ONLY
int runX11(const char* argv0) {
  (void)argv0;
  std::fprintf(stderr,
               "cnnbuddy-window: built without X11 (no libX11 found at build time).\n"
               "  Use the browser window instead: ./start.sh\n");
  return 2;
}
#else
int runX11(const char* argv0) {
  using namespace bb::x11;
  Display* dpy = XOpenDisplay(nullptr);
  if (!dpy) {
    std::fprintf(stderr,
                 "cnnbuddy-window: no X display found (DISPLAY is unset or unreachable).\n"
                 "  - on a desktop: run ./start.sh again from a graphical session\n"
                 "  - headless:     ./start.sh falls back to the browser window\n"
                 "  - or render a screenshot: cnnbuddy-window --selftest\n");
    return 2;
  }
  const int screen = XDefaultScreen(dpy);
  Window root = XRootWindow(dpy, screen);
  const int W = 1280, H = 800;
  Window win = XCreateSimpleWindow(dpy, root, 0, 0, W, H, 1, 0xE5DECE, 0xFAF7EF);
  XStoreName(dpy, win, "CNNbuddy - native window");
  XSelectInput(dpy, win, KeyPressMask | ButtonPressMask | ButtonReleaseMask | ExposureMask |
                             StructureNotifyMask);
  Atom wmDelete = XInternAtom(dpy, "WM_DELETE_WINDOW", 0);
  XSetWMProtocols(dpy, win, &wmDelete, 1);
  GC gc = XCreateGC(dpy, win, 0, nullptr);
  XMapWindow(dpy, win);
  XFlush(dpy);

  class X11Canvas final : public bb::Canvas {
  public:
    X11Canvas(Display* d, Window w, GC g, int ww, int hh) : dpy_(d), win_(w), gc_(g), w_(ww), h_(hh) {}
    int width() const override { return w_; }
    int height() const override { return h_; }
    void fillRect(int x, int y, int w, int h, uint32_t rgb) override {
      XSetForeground(dpy_, gc_, rgb);
      XFillRectangle(dpy_, win_, gc_, x, y, static_cast<unsigned>(w), static_cast<unsigned>(h));
    }
    void strokeRect(int x, int y, int w, int h, uint32_t rgb) override {
      XSetForeground(dpy_, gc_, rgb);
      XDrawRectangle(dpy_, win_, gc_, x, y, static_cast<unsigned>(w - 1), static_cast<unsigned>(h - 1));
    }
    void drawLine(int x1, int y1, int x2, int y2, uint32_t rgb) override {
      XSetForeground(dpy_, gc_, rgb);
      XDrawLine(dpy_, win_, gc_, x1, y1, x2, y2);
    }
    void setSize(int w, int h) { w_ = w; h_ = h; }

  private:
    Display* dpy_;
    Window win_;
    GC gc_;
    int w_, h_;
  };

  bb::ui::State s;
  loadEngineFacts(s);
  refreshSim(s);
  {
    std::lock_guard<std::mutex> g(s.mu);
    s.status = "ready - click a block, then Check / Train / Export";
    s.pushLog("CNNbuddy native window (C++ core) - everything runs on this PC");
    s.pushLog("datasets come from native/tools/fetch_datasets.py; synthetic works offline");
  }

  X11Canvas canvas(dpy, win, gc, W, H);
  int winW = W, winH = H;
  bool running = true;
  bool dirty = true;
  std::atomic<bool> dummyRunning{true}; // keep API simple for startTrain
  auto refresh = [&] {
    refreshSim(s);
    dirty = true;
  };

  auto dispatch = [&](const std::string& action) {
    if (action.empty()) return;
    if (action == "check" || action == "export") {
      const std::string st = engineRun(s, action);
      if (!st.empty()) {
        std::lock_guard<std::mutex> g(s.mu);
        s.status = st;
      }
      dirty = true;
      return;
    }
    if (action == "train") {
      startTrain(s, dummyRunning);
      dirty = true;
      return;
    }
    const std::string st = bb::ui::applyAction(s, action);
    if (!st.empty()) {
      std::lock_guard<std::mutex> g(s.mu);
      s.status = st;
    }
    if (action.rfind("add:", 0) == 0 || action.rfind("preset:", 0) == 0 ||
        action.rfind("ds:", 0) == 0 || action == "clear" || action == "up" ||
        action == "down" || action == "del")
      refresh();
    dirty = true;
  };

  int connFd = XConnectionNumber(dpy);
  while (running) {
    while (XPending(dpy)) {
      XEvent ev;
      XNextEvent(dpy, &ev);
      switch (ev.type) {
        case Expose:
          dirty = true;
          break;
        case ConfigureNotify:
          if (ev.xconfigure.width != winW || ev.xconfigure.height != winH) {
            winW = ev.xconfigure.width;
            winH = ev.xconfigure.height;
            canvas.setSize(winW, winH);
            dirty = true;
          }
          break;
        case ClientMessage:
          if (static_cast<Atom>(ev.xclient.data.l[0]) == wmDelete) running = false;
          break;
        case ButtonRelease: {
          const int b = static_cast<int>(ev.xbutton.button);
          if (b == 4 || b == 5) { // wheel: scroll canvas or log by region
            const std::string a = bb::ui::hitAt(s, ev.xbutton.x, ev.xbutton.y);
            if (a.rfind("sel:", 0) == 0 || a.empty()) {
              s.canvasScroll = std::max(0, s.canvasScroll + (b == 4 ? -1 : 1));
            } else {
              bb::ui::applyAction(s, b == 4 ? "logup" : "logdn");
            }
            dirty = true;
            break;
          }
          const std::string action = bb::ui::hitAt(s, ev.xbutton.x, ev.xbutton.y);
          dispatch(action);
          break;
        }
        case KeyPress: {
          const KeySym ks = XLookupKeysym(&ev.xkey, 0);
          if (ks == XK_Escape) running = false;
          else if (ks == XK_Delete || ks == XK_BackSpace) dispatch("del");
          else if (ks == XK_Up) dispatch("up");
          else if (ks == XK_Down) dispatch("down");
          else if (ks == XK_Page_Up) { s.canvasScroll = std::max(0, s.canvasScroll - 3); dirty = true; }
          else if (ks == XK_Page_Down) { s.canvasScroll += 3; dirty = true; }
          break;
        }
        default:
          break;
      }
    }
    // worker-thread log lines arrive asynchronously
    {
      static size_t lastLogSize = 0;
      std::lock_guard<std::mutex> g(s.mu);
      if (s.log.size() != lastLogSize) {
        lastLogSize = s.log.size();
        dirty = true;
      }
      if (s.busy) dirty = true;
    }
    if (dirty) {
      bb::ui::render(canvas, s);
      XFlush(dpy);
      dirty = false;
    }
    // wait for X events, but wake up to poll worker progress
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(connFd, &fds);
    timeval tv{0, 100 * 1000};
    select(connFd + 1, &fds, nullptr, nullptr, &tv);
  }

  XFreeGC(dpy, gc);
  XCloseDisplay(dpy);
  return 0;
}
#endif // CNNBUDDY_HEADLESS_ONLY

} // namespace

int main(int argc, char** argv) {
  ensureDataEnv(argv[0]);
  const char* out = "selftest.png";
  bool selftest = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--selftest") == 0) selftest = true;
    else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out = argv[++i];
    else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      std::printf(
          "CNNbuddy native window (C++ core)\n"
          "  cnnbuddy-window              open the desktop window (needs DISPLAY)\n"
          "  cnnbuddy-window --selftest   render the UI headless to a PNG\n"
          "      [--out file.png]\n");
      return 0;
    }
  }
  if (selftest) return runSelftest(out);
  return runX11(argv[0]);
}
