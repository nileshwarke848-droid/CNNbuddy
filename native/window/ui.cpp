// CNNbuddy native window — layout + interaction (backend-agnostic).
#include "ui.hpp"

#include <algorithm>
#include <cstdlib>

namespace cnnbuddy {
namespace ui {

// --- palette (matches the web app's cream theme + Scratch families) ---------
namespace {
constexpr uint32_t BG = 0xFAF7EF;
constexpr uint32_t PANEL = 0xFFFDF8;
constexpr uint32_t BORDER = 0xE5DECE;
constexpr uint32_t TEXT = 0x262119;
constexpr uint32_t MUTED = 0x8F887C;
constexpr uint32_t ACCENT = 0xC4632E;
constexpr uint32_t DARK = 0x2B2620;
constexpr uint32_t GREEN = 0x27734C;
constexpr uint32_t RED = 0xB3261E;
constexpr uint32_t WHITE = 0xFFFFFF;
constexpr uint32_t SELECT_BG = 0xF6E7D9;

// The engine writes U+00D7 (MULTIPLY SIGN) inside shape strings; the embedded
// window font is ASCII-only, so map any non-ASCII lead byte to "x" and drop
// the UTF-8 continuation bytes.
inline std::string asciiShape(std::string v) {
  std::string out;
  out.reserve(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    const auto b = static_cast<unsigned char>(v[i]);
    if ((b & 0xC0) == 0x80) continue;  // UTF-8 continuation byte
    out.push_back(b >= 0x80 ? 'x' : static_cast<char>(b));
  }
  return out;
}

constexpr int HEADER_H = 44;
constexpr int LEFT_W = 230;
constexpr int RIGHT_W = 252;
constexpr int LOG_H = 184;
constexpr int ROW_H = 40;
constexpr int ROW_GAP = 30;

const std::vector<Tool> TOOLS = {
    {"conv2d", "Conv2D"},        {"activation", "ReLU"},
    {"maxpool", "MaxPool"},      {"avgpool", "AvgPool"},
    {"batchnorm", "BatchNorm"},  {"dropout", "Dropout"},
    {"dense", "Dense"},          {"flatten", "Flatten"},
    {"gap", "Global Avg Pool"},  {"start", "Start"},
    {"end", "End"},              {"note", "Note"},
};

std::string clipText(const std::string& s, int maxW) {
  const int maxChars = maxW / font::CELL_W;
  if (maxChars <= 1) return "";
  if (static_cast<int>(s.size()) <= maxChars) return s;
  return s.substr(0, static_cast<size_t>(maxChars - 1)) + ".";
}

std::string fmtNum(long long n) {
  std::string s = std::to_string(n);
  std::string out;
  int count = 0;
  for (auto it = s.rbegin(); it != s.rend(); ++it) {
    if (count > 0 && count % 3 == 0) out += ',';
    out += *it;
    ++count;
  }
  std::reverse(out.begin(), out.end());
  return out;
}

std::string pnumStr(const Json& params, const char* k, long long dflt) {
  return std::to_string(params.pyInt(k, dflt));
}

std::string paramSummary(const Layer& l) {
  if (l.type == "conv2d")
    return "f" + pnumStr(l.params, "filters", 32) + " k" + pnumStr(l.params, "kernel", 3) +
           " s" + pnumStr(l.params, "stride", 1) + " p" + pnumStr(l.params, "padding", 1);
  if (l.type == "dense") return "units " + pnumStr(l.params, "units", 128);
  if (l.type == "dropout") return "rate " + std::to_string(l.params.num("rate", 0.3));
  if (l.type == "maxpool" || l.type == "avgpool")
    return pnumStr(l.params, "size", 2) + "x" + pnumStr(l.params, "size", 2) +
           " s" + pnumStr(l.params, "stride", 2);
  if (l.type == "activation") return l.params.str("kind", "relu");
  if (l.type == "note") return l.params.str("text", "");
  return "";
}

void panel(Canvas& c, int x, int y, int w, int h) {
  c.fillRect(x, y, w, h, PANEL);
}

void sectionTitle(Canvas& c, int x, int y, const std::string& s) {
  c.text(x, y, s, MUTED);
}

bool badLine(const std::string& line) {
  return line.find("cannot") != std::string::npos || line.find("refus") != std::string::npos ||
         line.find("error") != std::string::npos || line.find("missing") != std::string::npos ||
         line.find("FAIL") != std::string::npos;
}

} // namespace

// ---------------------------------------------------------------------------
uint32_t familyColor(const std::string& type) {
  if (type == "conv2d" || type == "pad" || type == "resblock" || type == "bottleneck" ||
      type == "invertedresidual")
    return 0x4C97FF; // Looking
  if (type == "activation") return 0x9966FF;                       // Gates
  if (type == "maxpool" || type == "avgpool" || type == "gap" || type == "globalmaxpool" ||
      type == "adaptivepool" || type == "upsample" || type == "flatten" ||
      type == "convtranspose" || type == "pixelshuffle")
    return 0xFF8C1A; // Shape & size
  if (type == "seblock" || type == "spatialattention") return 0xFF6680; // Attention
  if (type == "batchnorm" || type == "groupnorm") return 0x59C059;      // Steady
  if (type == "dropout" || type == "dropout2d" || type == "alphadropout" || type == "gaussnoise")
    return 0xFFBF00; // Hold-back
  if (type == "dense") return 0xE64D4D; // Deciding
  return 0x8F887C;                      // Canvas markers
}
uint32_t familyText(const std::string& type) {
  const uint32_t c = familyColor(type);
  return (c == 0xFFBF00) ? TEXT : WHITE;
}

const std::vector<Tool>& tools() { return TOOLS; }

Layer makeLayer(const std::string& type) {
  Layer l;
  l.type = type;
  if (type == "conv2d") {
    l.label = "Conv2D";
    l.params.set("filters", Json::of(32));
    l.params.set("kernel", Json::of(3));
    l.params.set("stride", Json::of(1));
    l.params.set("padding", Json::of(1));
  } else if (type == "activation") {
    l.label = "ReLU";
    l.params.set("kind", Json::of("relu"));
  } else if (type == "maxpool") {
    l.label = "MaxPool";
    l.params.set("size", Json::of(2));
    l.params.set("stride", Json::of(2));
  } else if (type == "avgpool") {
    l.label = "AvgPool";
    l.params.set("size", Json::of(2));
    l.params.set("stride", Json::of(2));
  } else if (type == "batchnorm") {
    l.label = "BatchNorm";
  } else if (type == "dropout") {
    l.label = "Dropout";
    l.params.set("rate", Json::of(0.3));
  } else if (type == "dense") {
    l.label = "Dense";
    l.params.set("units", Json::of(128));
  } else if (type == "flatten") {
    l.label = "Flatten";
  } else if (type == "gap") {
    l.label = "Global Avg Pool";
  } else if (type == "start") {
    l.label = "Start";
  } else if (type == "end") {
    l.label = "End";
  } else if (type == "note") {
    l.label = "Note";
    l.params.set("text", Json::of("note"));
  } else {
    l.label = type;
  }
  return l;
}

// ---------------------------------------------------------------------------
void render(Canvas& c, State& s) {
  const int W = c.width(), H = c.height();
  s.hits.clear();
  c.fillRect(0, 0, W, H, BG);

  if (W < 940 || H < 640) {
    c.text(20, 20, "window too small - make it at least 940x640", RED);
    return;
  }

  auto hit = [&](int x, int y, int w, int h, const std::string& a) {
    s.hits.push_back({x, y, w, h, a});
  };

  std::string status;
  bool busy;
  {
    std::lock_guard<std::mutex> g(s.mu);
    status = s.status;
    busy = s.busy;
  }

  // ---- header -------------------------------------------------------------
  c.fillRect(0, 0, W, HEADER_H, PANEL);
  c.drawLine(0, HEADER_H - 1, W, HEADER_H - 1, BORDER);
  c.fillRect(12, 10, 24, 24, DARK);
  c.text(17, 15, "B", WHITE);
  c.text(46, 15, "CNNbuddy - native window (C++ core)", TEXT);
  const std::string st = (busy ? "training... " : "") + status;
  c.text(W - 16 - Canvas::textWidth(st), 15, st, busy ? ACCENT : MUTED);

  // ---- left: block toolbox ------------------------------------------------
  const int logTop = H - LOG_H;
  const int leftH = logTop - HEADER_H;
  panel(c, 0, HEADER_H, LEFT_W, leftH);
  c.drawLine(LEFT_W - 1, HEADER_H, LEFT_W - 1, H, BORDER);
  sectionTitle(c, 12, HEADER_H + 12, "BLOCKS  (click to add)");
  int ty = HEADER_H + 36;
  for (const Tool& t : tools()) {
    const std::string type = t.type;
    c.fillRect(10, ty, LEFT_W - 20, 30, WHITE);
    c.strokeRect(10, ty, LEFT_W - 20, 30, BORDER);
    c.fillRect(10, ty, 5, 30, familyColor(type));
    c.text(24, ty + 8, clipText(t.label, LEFT_W - 44), TEXT);
    hit(10, ty, LEFT_W - 20, 30, "add:" + type);
    ty += 36;
  }

  // ---- centre: the canvas chain -------------------------------------------
  const int cx = LEFT_W, cy = HEADER_H;
  const int cw = W - LEFT_W - RIGHT_W, ch = logTop - HEADER_H;
  // (background already BG)
  if (s.layers.empty()) {
    const std::string msg = "click a block on the left to start - or load a preset";
    c.text(cx + (cw - Canvas::textWidth(msg)) / 2, cy + ch / 2 - 7, msg, MUTED);
  } else {
    const int blockW = std::max(300, cw - 360);
    const int startX = cx + (cw - blockW) / 2 - 70;
    const int n = static_cast<int>(s.layers.size());
    const int totalH = n * (ROW_H + ROW_GAP);
    const int baseY = cy + std::max(10, (ch - std::min(totalH, ch)) / 2);
    for (int i = 0; i < n; ++i) {
      const int y = baseY + i * (ROW_H + ROW_GAP) - s.canvasScroll * ROW_H;
      if (y + ROW_H > cy + ch || y < cy + 4) continue; // clip to the centre region
      const Layer& l = s.layers[static_cast<size_t>(i)];
      const uint32_t col = familyColor(l.type);
      if (i == s.selected) c.strokeRect(startX - 3, y - 3, blockW + 6, ROW_H + 6, TEXT);
      c.fillRect(startX, y, blockW, ROW_H, col);
      const uint32_t tc = familyText(l.type);
      c.text(startX + 10, y + 13, std::to_string(i), tc);
      c.text(startX + 10 + font::CELL_W * (std::to_string(i).size() + 1) + 6, y + 13, l.label, tc);
      const std::string sum = paramSummary(l);
      if (!sum.empty())
        c.text(startX + blockW - 10 - Canvas::textWidth(sum), y + 13, sum, tc);
      // shapes to the right, from the same simulator the whole app uses
      if (i < static_cast<int>(s.records.size())) {
        const Json& r = s.records.at(static_cast<size_t>(i));
        const std::string sh = asciiShape(r.str("inShape")) + " -> " + asciiShape(r.str("outShape"));
        c.text(startX + blockW + 14, y + 13, sh, MUTED);
      }
      hit(startX, y, blockW, ROW_H, "sel:" + std::to_string(i));
      // arrow to the next block
      if (i + 1 < n) {
        const int ax = startX + blockW / 2;
        c.drawLine(ax, y + ROW_H + 4, ax, y + ROW_H + ROW_GAP - 6, MUTED);
        c.fillRect(ax - 3, y + ROW_H + ROW_GAP - 8, 7, 4, MUTED);
      }
    }
  }

  // ---- right panel --------------------------------------------------------
  const int rx = W - RIGHT_W;
  panel(c, rx, HEADER_H, RIGHT_W, H - HEADER_H);
  c.drawLine(rx, HEADER_H, rx, H, BORDER);
  int ry = HEADER_H + 12;
  sectionTitle(c, rx + 12, ry, "DATASET");
  ry += 24;
  if (const Json* dsList = s.datasets.find("datasets"); dsList && dsList->isArr()) {
    for (size_t i = 0; i < dsList->size(); ++i) {
      const Json& d = dsList->at(i);
      const std::string id = d.str("id");
      const bool avail = d.getBool("available");
      const bool sel = (id == s.dataset);
      if (sel) {
        c.fillRect(rx + 8, ry, RIGHT_W - 16, 26, SELECT_BG);
        c.strokeRect(rx + 8, ry, RIGHT_W - 16, 26, ACCENT);
      }
      const std::string name = clipText(d.str("name", id), RIGHT_W - 76);
      c.text(rx + 14, ry + 6, name, sel ? TEXT : (avail ? TEXT : MUTED));
      c.text(rx + RIGHT_W - 46, ry + 6, avail ? "[ok]" : "[--]", avail ? GREEN : MUTED);
      hit(rx + 8, ry, RIGHT_W - 16, 26, "ds:" + id);
      ry += 28;
    }
  }
  ry += 8;
  sectionTitle(c, rx + 12, ry, "PRESETS");
  ry += 24;
  if (s.presets.isArr()) {
    const Json* ps = &s.presets;
    for (size_t i = 0; i < ps->size(); ++i) {
      const Json& p = ps->at(i);
      const std::string id = p.str("id");
      const bool trains = p.getBool("trains");
      c.fillRect(rx + 8, ry, RIGHT_W - 16, 24, WHITE);
      c.strokeRect(rx + 8, ry, RIGHT_W - 16, 24, BORDER);
      c.fillRect(rx + 8, ry, 4, 24, trains ? GREEN : MUTED);
      c.text(rx + 18, ry + 5, clipText(p.str("name", id), RIGHT_W - 70), TEXT);
      c.text(rx + RIGHT_W - 34, ry + 5, trains ? "run" : "shp", trains ? GREEN : MUTED);
      hit(rx + 8, ry, RIGHT_W - 16, 24, "preset:" + id);
      ry += 26;
    }
  }
  ry += 8;
  sectionTitle(c, rx + 12, ry, "RUN SETTINGS");
  ry += 24;
  // epochs stepper
  c.text(rx + 14, ry + 6, "epochs", TEXT);
  c.text(rx + 84, ry + 6, std::to_string(s.epochs), ACCENT);
  c.fillRect(rx + 150, ry, 24, 24, WHITE);
  c.strokeRect(rx + 150, ry, 24, 24, BORDER);
  c.text(rx + 157, ry + 5, "-", TEXT);
  hit(rx + 150, ry, 24, 24, "ep-");
  c.fillRect(rx + 182, ry, 24, 24, WHITE);
  c.strokeRect(rx + 182, ry, 24, 24, BORDER);
  c.text(rx + 189, ry + 5, "+", TEXT);
  hit(rx + 182, ry, 24, 24, "ep+");
  ry += 30;
  c.text(rx + 14, ry + 6, "samples", TEXT);
  c.text(rx + 84, ry + 6, std::to_string(s.samples), ACCENT);
  c.fillRect(rx + 150, ry, 24, 24, WHITE);
  c.strokeRect(rx + 150, ry, 24, 24, BORDER);
  c.text(rx + 157, ry + 5, "-", TEXT);
  hit(rx + 150, ry, 24, 24, "sp-");
  c.fillRect(rx + 182, ry, 24, 24, WHITE);
  c.strokeRect(rx + 182, ry, 24, 24, BORDER);
  c.text(rx + 189, ry + 5, "+", TEXT);
  hit(rx + 182, ry, 24, 24, "sp+");
  ry += 34;
  c.text(rx + 14, ry, "params: " + fmtNum(s.params), TEXT);
  ry += 20;
  c.text(rx + 14, ry, std::to_string(s.layers.size()) + " blocks", MUTED);
  ry += 30;

  // action buttons
  const int bw = (RIGHT_W - 32 - 10) / 2, bh = 34;
  auto button = [&](int col, int row, const std::string& label, uint32_t bg, uint32_t fg,
                    const std::string& action, bool enabled) {
    const int bx = rx + 12 + col * (bw + 10), by = ry + row * (bh + 8);
    c.fillRect(bx, by, bw, bh, enabled ? bg : BORDER);
    c.strokeRect(bx, by, bw, bh, enabled ? bg : BORDER);
    c.text(bx + (bw - Canvas::textWidth(label)) / 2, by + 10, label, enabled ? fg : MUTED);
    if (enabled) hit(bx, by, bw, bh, action);
  };
  const bool canTrain = !busy && !s.layers.empty();
  button(0, 0, "Check", DARK, WHITE, "check", !s.layers.empty());
  button(1, 0, busy ? "Training" : "Train", ACCENT, WHITE, "train", canTrain);
  button(0, 1, "Export", GREEN, WHITE, "export", !s.layers.empty());
  button(1, 1, "Clear", WHITE, TEXT, "clear", !s.layers.empty());
  ry += 2 * (bh + 8) + 6;

  // selected-block actions
  const bool hasSel = s.selected >= 0 && s.selected < static_cast<int>(s.layers.size());
  const int sw = (RIGHT_W - 32 - 16) / 3;
  auto smallBtn = [&](int col, const std::string& label, const std::string& action) {
    const int bx = rx + 12 + col * (sw + 8), by = ry;
    c.fillRect(bx, by, sw, 26, hasSel ? WHITE : PANEL);
    c.strokeRect(bx, by, sw, 26, BORDER);
    c.text(bx + (sw - Canvas::textWidth(label)) / 2, by + 6, label, hasSel ? TEXT : MUTED);
    if (hasSel) hit(bx, by, sw, 26, action);
  };
  smallBtn(0, "Up", "up");
  smallBtn(1, "Down", "down");
  smallBtn(2, "Remove", "del");
  ry += 34;
  c.text(rx + 14, ry, "v1 limits: fixed block", MUTED);
  ry += 16;
  c.text(rx + 14, ry, "defaults; full app retunes", MUTED);

  // ---- bottom-left: log ---------------------------------------------------
  panel(c, 0, logTop, W - RIGHT_W, LOG_H);
  c.drawLine(0, logTop, W - RIGHT_W, logTop, BORDER);
  sectionTitle(c, 12, logTop + 8, "LOG");
  c.fillRect(W - RIGHT_W - 64, logTop + 4, 26, 20, WHITE);
  c.strokeRect(W - RIGHT_W - 64, logTop + 4, 26, 20, BORDER);
  c.text(W - RIGHT_W - 57, logTop + 7, "^", TEXT);
  hit(W - RIGHT_W - 64, logTop + 4, 26, 20, "logup");
  c.fillRect(W - RIGHT_W - 34, logTop + 4, 26, 20, WHITE);
  c.strokeRect(W - RIGHT_W - 34, logTop + 4, 26, 20, BORDER);
  c.text(W - RIGHT_W - 27, logTop + 7, "v", TEXT);
  hit(W - RIGHT_W - 34, logTop + 4, 26, 20, "logdn");
  {
    std::lock_guard<std::mutex> g(s.mu);
    const int lineH = font::CELL_H + 4;
    const int visible = (LOG_H - 34) / lineH;
    const int n = static_cast<int>(s.log.size());
    int shown = 0;
    for (int k = s.logScroll; k < n && shown < visible; ++k, ++shown) {
      const int idx = n - 1 - k;
      const std::string& line = s.log[static_cast<size_t>(idx)];
      const int y = logTop + LOG_H - lineH * (shown + 1) + 2;
      c.text(12, y, clipText(line, W - RIGHT_W - 90), badLine(line) ? RED : TEXT);
    }
  }
}

std::string hitAt(const State& s, int x, int y) {
  for (auto it = s.hits.rbegin(); it != s.hits.rend(); ++it) {
    if (x >= it->x && y >= it->y && x < it->x + it->w && y < it->y + it->h) return it->action;
  }
  return "";
}

// ---------------------------------------------------------------------------
std::string applyAction(State& s, const std::string& action) {
  if (action.rfind("add:", 0) == 0) {
    const std::string type = action.substr(4);
    s.layers.push_back(makeLayer(type));
    s.selected = static_cast<int>(s.layers.size()) - 1;
    s.canvasScroll = std::max(0, static_cast<int>(s.layers.size()) - 8);
    return "added " + type;
  }
  if (action.rfind("sel:", 0) == 0) {
    s.selected = std::atoi(action.c_str() + 4);
    return "";
  }
  if (action == "up" && s.selected > 0) {
    std::swap(s.layers[static_cast<size_t>(s.selected)],
              s.layers[static_cast<size_t>(s.selected - 1)]);
    --s.selected;
    return "moved up";
  }
  if (action == "down" && s.selected >= 0 && s.selected + 1 < static_cast<int>(s.layers.size())) {
    std::swap(s.layers[static_cast<size_t>(s.selected)],
              s.layers[static_cast<size_t>(s.selected + 1)]);
    ++s.selected;
    return "moved down";
  }
  if (action == "del" && s.selected >= 0 && s.selected < static_cast<int>(s.layers.size())) {
    const std::string t = s.layers[static_cast<size_t>(s.selected)].type;
    s.layers.erase(s.layers.begin() + s.selected);
    if (s.selected >= static_cast<int>(s.layers.size())) s.selected = static_cast<int>(s.layers.size()) - 1;
    return "removed " + t;
  }
  if (action == "clear") {
    s.layers.clear();
    s.selected = -1;
    s.canvasScroll = 0;
    return "canvas cleared";
  }
  if (action.rfind("preset:", 0) == 0) {
    const std::string id = action.substr(7);
    if (s.presets.isArr()) {
      const Json* ps = &s.presets;
      for (size_t i = 0; i < ps->size(); ++i) {
        const Json& p = ps->at(i);
        if (p.str("id") != id) continue;
        const Json* layers = p.find("layers");
        if (!layers || !layers->isArr()) return "preset has no layers";
        s.layers.clear();
        for (size_t j = 0; j < layers->size(); ++j) {
          const Json& l = layers->at(j);
          Layer nl;
          nl.type = l.str("type");
          nl.label = l.str("label", nl.type);
          if (const Json* pr = l.find("params"); pr) nl.params = *pr;
          s.layers.push_back(std::move(nl));
        }
        s.selected = -1;
        s.canvasScroll = 0;
        return "loaded preset " + id;
      }
    }
    return "unknown preset " + id;
  }
  if (action.rfind("ds:", 0) == 0) {
    const std::string id = action.substr(3);
    s.dataset = id;
    if (const Json* dsList = s.datasets.find("datasets"); dsList) {
      for (size_t i = 0; i < dsList->size(); ++i) {
        const Json& d = dsList->at(i);
        if (d.str("id") == id && !d.getBool("available")) return "dataset: " + d.str("why");
      }
    }
    return "dataset: " + id;
  }
  if (action == "ep-") { s.epochs = std::max(1, s.epochs - 1); return ""; }
  if (action == "ep+") { s.epochs = std::min(20, s.epochs + 1); return ""; }
  if (action == "sp-") { s.samples = std::max(200, s.samples - 200); return ""; }
  if (action == "sp+") { s.samples = std::min(4000, s.samples + 200); return ""; }
  if (action == "logup") {
    std::lock_guard<std::mutex> g(s.mu);
    const int maxScroll = std::max(0, static_cast<int>(s.log.size()) - 1);
    s.logScroll = std::min(maxScroll, s.logScroll + 3);
    return "";
  }
  if (action == "logdn") {
    std::lock_guard<std::mutex> g(s.mu);
    s.logScroll = std::max(0, s.logScroll - 3);
    return "";
  }
  return "";
}

} // namespace ui
} // namespace cnnbuddy
