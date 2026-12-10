#pragma once
// ---------------------------------------------------------------------------
// CNNbuddy native window — layout + interaction state.
// render() draws the whole window onto any Canvas and fills the hit list;
// main.cpp maps clicks/keys to actions. The same render() drives the X11
// window and the headless PNG self-test, so what you see in the self-test
// is exactly what the window draws.
// ---------------------------------------------------------------------------
#include <mutex>
#include <string>
#include <vector>

#include "canvas.hpp"
#include "json.hpp"

namespace cnnbuddy {
namespace ui {

struct Layer {
  std::string type, label;
  Json params = Json::makeObj();
};

struct Hit {
  int x = 0, y = 0, w = 0, h = 0;
  std::string action;
};

struct State {
  std::vector<Layer> layers;
  Json records = Json::makeArr();   // simulateShapes() output for `layers`
  long long params = 0;
  int selected = -1;
  std::string dataset = "synthetic";
  Json datasets = Json::makeObj();  // op:"datasets" response
  Json presets = Json::makeArr();   // op:"presets" → .presets
  int epochs = 3;
  int samples = 800;
  std::string status = "ready";
  bool busy = false;
  int logScroll = 0;                // lines scrolled up from the bottom
  int canvasScroll = 0;
  std::vector<std::string> log;
  std::vector<Hit> hits;
  mutable std::mutex mu;            // guards log/status/busy (worker threads)

  void pushLog(const std::string& line) {
    std::lock_guard<std::mutex> g(mu);
    log.push_back(line);
    if (log.size() > 600) log.erase(log.begin(), log.begin() + 100);
    logScroll = 0;
  }
};

// Family colours — identical to frontend/src/lib/families.ts.
uint32_t familyColor(const std::string& type);
uint32_t familyText(const std::string& type); // readable text on that colour

// Every block the native v1 toolbox offers (honest subset of the 139).
struct Tool {
  const char* type;
  const char* label;
};
const std::vector<Tool>& tools();
Layer makeLayer(const std::string& type); // label + honest default params

// Draw everything; fills s.hits for click dispatch.
void render(Canvas& c, State& s);
std::string hitAt(const State& s, int x, int y);

// Apply one action string (from hitAt / keys). Engine work happens in main.cpp
// via wantsRun_* flags — this only mutates UI state.
// Returns a short status line, or "" for unknown/no-op.
std::string applyAction(State& s, const std::string& action);

} // namespace ui
} // namespace cnnbuddy
