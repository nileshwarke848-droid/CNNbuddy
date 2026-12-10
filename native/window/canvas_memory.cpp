// MemoryCanvas — headless rendering + minimal PNG writer (stored deflate).
#include "canvas.hpp"

#include <cstdio>

namespace cnnbuddy {
namespace {

uint32_t crcTable[256];
bool crcInit = false;
void initCrc() {
  for (uint32_t n = 0; n < 256; ++n) {
    uint32_t c = n;
    for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    crcTable[n] = c;
  }
  crcInit = true;
}
uint32_t crc32(const unsigned char* data, size_t len, uint32_t crc = 0xFFFFFFFFu) {
  if (!crcInit) initCrc();
  for (size_t i = 0; i < len; ++i) crc = crcTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
  return crc;
}
uint32_t adler32(const unsigned char* data, size_t len) {
  uint32_t a = 1, b = 0;
  for (size_t i = 0; i < len; ++i) {
    a = (a + data[i]) % 65521;
    b = (b + a) % 65521;
  }
  return (b << 16) | a;
}
void put32(std::vector<unsigned char>& v, uint32_t x) {
  v.push_back(static_cast<unsigned char>(x >> 24));
  v.push_back(static_cast<unsigned char>(x >> 16));
  v.push_back(static_cast<unsigned char>(x >> 8));
  v.push_back(static_cast<unsigned char>(x));
}

} // namespace

void MemoryCanvas::fillRect(int x, int y, int w, int h, uint32_t rgb) {
  if (x < 0) { w += x; x = 0; }
  if (y < 0) { h += y; y = 0; }
  if (x + w > w_) w = w_ - x;
  if (y + h > h_) h = h_ - y;
  for (int yy = 0; yy < h; ++yy)
    for (int xx = 0; xx < w; ++xx) put(x + xx, y + yy, rgb);
}
void MemoryCanvas::strokeRect(int x, int y, int w, int h, uint32_t rgb) {
  fillRect(x, y, w, 1, rgb);
  fillRect(x, y + h - 1, w, 1, rgb);
  fillRect(x, y, 1, h, rgb);
  fillRect(x + w - 1, y, 1, h, rgb);
}
void MemoryCanvas::drawLine(int x1, int y1, int x2, int y2, uint32_t rgb) {
  const int dx = x2 > x1 ? x2 - x1 : x1 - x2, sx = x1 < x2 ? 1 : -1;
  const int dy = y2 > y1 ? y1 - y2 : y2 - y1, sy = y1 < y2 ? 1 : -1;
  int err = dx + dy;
  while (true) {
    put(x1, y1, rgb);
    if (x1 == x2 && y1 == y2) break;
    const int e2 = 2 * err;
    if (e2 >= dy) { err += dy; x1 += sx; }
    if (e2 <= dx) { err += dx; y1 += sy; }
  }
}

bool MemoryCanvas::savePng(const std::string& path) const {
  // Raw scanlines: filter byte 0 + RGB (drop alpha — fully opaque here).
  std::vector<unsigned char> raw;
  raw.reserve(static_cast<size_t>(h_) * (w_ * 3 + 1));
  for (int y = 0; y < h_; ++y) {
    raw.push_back(0);
    for (int x = 0; x < w_; ++x) {
      const size_t o = (static_cast<size_t>(y) * w_ + x) * 4;
      raw.push_back(px_[o]);
      raw.push_back(px_[o + 1]);
      raw.push_back(px_[o + 2]);
    }
  }
  // zlib stream: header + stored deflate blocks (≤65535 bytes each) + adler32
  std::vector<unsigned char> idat;
  idat.push_back(0x78);
  idat.push_back(0x01);
  size_t off = 0;
  while (off < raw.size()) {
    const size_t chunk = raw.size() - off > 65535 ? 65535 : raw.size() - off;
    const bool final = off + chunk >= raw.size();
    idat.push_back(final ? 1 : 0); // BFINAL, BTYPE=00 (stored)
    idat.push_back(static_cast<unsigned char>(chunk & 0xFF));
    idat.push_back(static_cast<unsigned char>(chunk >> 8));
    idat.push_back(static_cast<unsigned char>(~chunk & 0xFF));
    idat.push_back(static_cast<unsigned char>(~chunk >> 8));
    idat.insert(idat.end(), raw.begin() + static_cast<long>(off),
                raw.begin() + static_cast<long>(off + chunk));
    off += chunk;
  }
  put32(idat, adler32(raw.data(), raw.size()));

  std::vector<unsigned char> out;
  const unsigned char sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>(sig[i]));
  auto chunk = [&](const char* type, const std::vector<unsigned char>& data) {
    put32(out, static_cast<uint32_t>(data.size()));
    const size_t typePos = out.size();
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(type[i]));
    out.insert(out.end(), data.begin(), data.end());
    // PNG CRC = standard CRC-32 with init and final XOR
    const uint32_t crc = crc32(out.data() + typePos, 4 + data.size()) ^ 0xFFFFFFFFu;
    put32(out, crc);
  };
  std::vector<unsigned char> ihdr;
  put32(ihdr, static_cast<uint32_t>(w_));
  put32(ihdr, static_cast<uint32_t>(h_));
  ihdr.push_back(8);  // bit depth
  ihdr.push_back(2);  // colour type: truecolour
  ihdr.push_back(0);  // compression
  ihdr.push_back(0);  // filter
  ihdr.push_back(0);  // interlace
  chunk("IHDR", ihdr);
  chunk("IDAT", idat);
  chunk("IEND", {});

  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return ok;
}

} // namespace cnnbuddy
