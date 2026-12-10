#pragma once
// ---------------------------------------------------------------------------
// CNNbuddy native window — drawing surface.
// One layout, two backends: X11 (the real window) and Memory (headless
// self-test that renders the same pixels to a PNG — that is how the sandbox
// proves the window looks right without a display server).
// Text uses the embedded bitmap font (font_bits.hpp): no font files, no
// fontconfig, identical glyphs on every machine.
// ---------------------------------------------------------------------------
#include <cstdint>
#include <string>
#include <vector>

#include "font_bits.hpp"

namespace cnnbuddy {

class Canvas {
public:
  virtual ~Canvas() = default;
  virtual int width() const = 0;
  virtual int height() const = 0;
  virtual void fillRect(int x, int y, int w, int h, uint32_t rgb) = 0;
  virtual void strokeRect(int x, int y, int w, int h, uint32_t rgb) = 0;
  virtual void drawLine(int x1, int y1, int x2, int y2, uint32_t rgb) = 0;

  // Text drawn with the embedded font; y is the TOP of the cell.
  void text(int x, int y, const std::string& s, uint32_t rgb) {
    int cx = x;
    for (unsigned char c : s) {
      if (c == '\n') { cx = x; y += font::CELL_H + 2; continue; }
      const int gi = static_cast<int>(c) - font::FIRST_CHAR;
      if (gi >= 0 && gi < font::CHAR_COUNT) {
        for (int row = 0; row < font::CELL_H; ++row) {
          const unsigned short bits = font::GLYPHS[gi][row];
          if (!bits) continue;
          // run-length: collapse consecutive set pixels into one fillRect
          int runStart = -1;
          for (int col = 0; col <= font::CELL_W; ++col) {
            const bool set = col < font::CELL_W && (bits & (1u << (font::CELL_W - 1 - col)));
            if (set && runStart < 0) runStart = col;
            if (!set && runStart >= 0) {
              fillRect(cx + runStart, y + row, col - runStart, 1, rgb);
              runStart = -1;
            }
          }
        }
      }
      cx += font::CELL_W;
    }
  }
  static int textWidth(const std::string& s) {
    int n = 0, mx = 0;
    for (unsigned char c : s) {
      if (c == '\n') { mx = mx > n ? mx : n; n = 0; continue; }
      ++n;
    }
    return (n > mx ? n : mx) * font::CELL_W;
  }
  static int textHeight(const std::string& s) {
    int lines = 1;
    for (unsigned char c : s) if (c == '\n') ++lines;
    return lines * (font::CELL_H + 2) - 2;
  }
};

// ---------------------------------------------------------------------------
// Headless RGBA canvas → PNG (stored-deflate writer: no zlib dependency).
// ---------------------------------------------------------------------------
class MemoryCanvas final : public Canvas {
public:
  MemoryCanvas(int w, int h) : w_(w), h_(h), px_(static_cast<size_t>(w) * h * 4, 0xFF) {}
  int width() const override { return w_; }
  int height() const override { return h_; }
  void fillRect(int x, int y, int w, int h, uint32_t rgb) override;
  void strokeRect(int x, int y, int w, int h, uint32_t rgb) override;
  void drawLine(int x1, int y1, int x2, int y2, uint32_t rgb) override;
  bool savePng(const std::string& path) const;

private:
  void put(int x, int y, uint32_t rgb) {
    if (x < 0 || y < 0 || x >= w_ || y >= h_) return;
    size_t o = (static_cast<size_t>(y) * w_ + x) * 4;
    px_[o] = static_cast<unsigned char>(rgb >> 16);
    px_[o + 1] = static_cast<unsigned char>(rgb >> 8);
    px_[o + 2] = static_cast<unsigned char>(rgb);
    px_[o + 3] = 255;
  }
  int w_, h_;
  std::vector<unsigned char> px_;
};

} // namespace cnnbuddy
