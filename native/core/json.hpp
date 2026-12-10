#pragma once
// ---------------------------------------------------------------------------
// CNNbuddy native core — minimal JSON (parse + dump), zero external deps.
// Just enough for the engine's stdin/stdout protocol and the layer graphs
// the app already stores as JSON (.cnnbuddy.json shape: {layers, meta}).
// ---------------------------------------------------------------------------
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cnnbuddy {

class Json {
public:
  enum class Type { Null, Bool, Int, Real, Str, Arr, Obj };

  Type t = Type::Null;
  bool b = false;
  long long i = 0;
  double r = 0.0;
  std::string s;
  std::vector<Json> a;
  std::vector<std::pair<std::string, Json>> o; // insertion-ordered object

  Json() = default;
  static Json makeObj() { Json j; j.t = Type::Obj; return j; }
  static Json makeArr() { Json j; j.t = Type::Arr; return j; }
  static Json of(bool v) { Json j; j.t = Type::Bool; j.b = v; return j; }
  static Json of(int v) { Json j; j.t = Type::Int; j.i = v; return j; }
  static Json of(long long v) { Json j; j.t = Type::Int; j.i = v; return j; }
  static Json of(double v) { Json j; j.t = Type::Real; j.r = v; return j; }
  static Json of(const std::string& v) { Json j; j.t = Type::Str; j.s = v; return j; }
  static Json of(const char* v) { Json j; j.t = Type::Str; j.s = v; return j; }

  bool isObj() const { return t == Type::Obj; }
  bool isArr() const { return t == Type::Arr; }
  bool isNum() const { return t == Type::Int || t == Type::Real; }

  // --- object access -------------------------------------------------------
  const Json* find(const std::string& key) const {
    if (t != Type::Obj) return nullptr;
    for (const auto& kv : o) if (kv.first == key) return &kv.second;
    return nullptr;
  }
  bool has(const std::string& key) const { return find(key) != nullptr; }
  void set(const std::string& key, Json v) {
    if (t != Type::Obj) { *this = makeObj(); }
    for (auto& kv : o) if (kv.first == key) { kv.second = std::move(v); return; }
    o.emplace_back(key, std::move(v));
  }

  // Python-ish .get(key, default) for strings / numbers.
  bool getBool(const std::string& key, bool dflt = false) const {
    const Json* v = find(key);
    if (!v || v->t != Type::Bool) return dflt;
    return v->b;
  }
  // The string VALUE of this node ("" when it isn't a string).
  std::string str() const { return t == Type::Str ? s : std::string(); }
  std::string str(const std::string& key, const std::string& dflt = "") const {
    const Json* v = find(key);
    if (!v || v->t != Type::Str) return dflt;
    return v->s;
  }
  // int(p.get(k, d)) semantics: truncate reals, default when absent/non-numeric.
  long long pyInt(const std::string& key, long long dflt) const {
    const Json* v = find(key);
    if (!v) return dflt;
    if (v->t == Type::Int) return v->i;
    if (v->t == Type::Real) return static_cast<long long>(v->r);
    return dflt;
  }
  // float(p.get(k, d)) semantics
  double num(const std::string& key, double dflt) const {
    const Json* v = find(key);
    if (!v) return dflt;
    if (v->t == Type::Int) return static_cast<double>(v->i);
    if (v->t == Type::Real) return v->r;
    return dflt;
  }

  // --- array access --------------------------------------------------------
  const Json& at(size_t idx) const {
    static const Json nullJson;
    if (t != Type::Arr || idx >= a.size()) return nullJson;
    return a[idx];
  }
  size_t size() const { return t == Type::Arr ? a.size() : (t == Type::Obj ? o.size() : 0); }
  void push(Json v) {
    if (t != Type::Arr) { *this = makeArr(); }
    a.push_back(std::move(v));
  }
  Json& operator[](size_t idx) {
    if (t != Type::Arr) { *this = makeArr(); }
    while (a.size() <= idx) a.push_back(Json());
    return a[idx];
  }

  // --- numbers as double (history metrics etc.) ----------------------------
  double asDouble() const {
    if (t == Type::Int) return static_cast<double>(i);
    if (t == Type::Real) return r;
    return 0.0;
  }
  long long asInt() const {
    if (t == Type::Int) return i;
    if (t == Type::Real) return static_cast<long long>(r);
    return 0;
  }

  // --- dump ----------------------------------------------------------------
  std::string dump() const {
    std::string out;
    dumpTo(out);
    return out;
  }

  // --- parse ---------------------------------------------------------------
  static Json parse(const std::string& text) {
    size_t pos = 0;
    Json v = parseValue(text, pos);
    skipWs(text, pos);
    if (pos != text.size()) throw std::runtime_error("json: trailing characters at offset " + std::to_string(pos));
    return v;
  }

private:
  void dumpTo(std::string& out) const {
    switch (t) {
      case Type::Null: out += "null"; break;
      case Type::Bool: out += b ? "true" : "false"; break;
      case Type::Int: out += std::to_string(i); break;
      case Type::Real: {
        if (!std::isfinite(r)) { out += "null"; break; }
        char buf[40];
        std::snprintf(buf, sizeof buf, "%.12g", r);
        out += buf;
        break;
      }
      case Type::Str: {
        out += '"';
        for (unsigned char c : s) {
          switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
              if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out += buf;
              } else {
                out += static_cast<char>(c);
              }
          }
        }
        out += '"';
        break;
      }
      case Type::Arr: {
        out += '[';
        for (size_t k = 0; k < a.size(); ++k) { if (k) out += ','; a[k].dumpTo(out); }
        out += ']';
        break;
      }
      case Type::Obj: {
        out += '{';
        for (size_t k = 0; k < o.size(); ++k) {
          if (k) out += ',';
          Json key(of(o[k].first));
          key.dumpTo(out);
          out += ':';
          o[k].second.dumpTo(out);
        }
        out += '}';
        break;
      }
    }
  }

  static void skipWs(const std::string& t, size_t& p) {
    while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\n' || t[p] == '\r')) ++p;
  }
  static Json parseValue(const std::string& t, size_t& p) {
    skipWs(t, p);
    if (p >= t.size()) throw std::runtime_error("json: unexpected end of input");
    char c = t[p];
    if (c == '{') return parseObj(t, p);
    if (c == '[') return parseArr(t, p);
    if (c == '"') { Json j; j.t = Type::Str; j.s = parseString(t, p); return j; }
    if (c == 't') { expect(t, p, "true"); return of(true); }
    if (c == 'f') { expect(t, p, "false"); return of(false); }
    if (c == 'n') { expect(t, p, "null"); return Json(); }
    return parseNumber(t, p);
  }
  static void expect(const std::string& t, size_t& p, const char* word) {
    for (const char* w = word; *w; ++w, ++p) {
      if (p >= t.size() || t[p] != *w) throw std::runtime_error(std::string("json: expected '") + word + "'");
    }
  }
  static Json parseObj(const std::string& t, size_t& p) {
    Json j = makeObj();
    ++p; // {
    skipWs(t, p);
    if (p < t.size() && t[p] == '}') { ++p; return j; }
    while (true) {
      skipWs(t, p);
      if (p >= t.size() || t[p] != '"') throw std::runtime_error("json: expected object key");
      std::string key = parseString(t, p);
      skipWs(t, p);
      if (p >= t.size() || t[p] != ':') throw std::runtime_error("json: expected ':'");
      ++p;
      j.o.emplace_back(key, parseValue(t, p));
      skipWs(t, p);
      if (p < t.size() && t[p] == ',') { ++p; continue; }
      if (p < t.size() && t[p] == '}') { ++p; return j; }
      throw std::runtime_error("json: expected ',' or '}' in object");
    }
  }
  static Json parseArr(const std::string& t, size_t& p) {
    Json j = makeArr();
    ++p; // [
    skipWs(t, p);
    if (p < t.size() && t[p] == ']') { ++p; return j; }
    while (true) {
      j.a.push_back(parseValue(t, p));
      skipWs(t, p);
      if (p < t.size() && t[p] == ',') { ++p; continue; }
      if (p < t.size() && t[p] == ']') { ++p; return j; }
      throw std::runtime_error("json: expected ',' or ']' in array");
    }
  }
  static std::string parseString(const std::string& t, size_t& p) {
    if (t[p] != '"') throw std::runtime_error("json: expected string");
    ++p;
    std::string out;
    while (p < t.size()) {
      char c = t[p++];
      if (c == '"') return out;
      if (c == '\\') {
        if (p >= t.size()) break;
        char e = t[p++];
        switch (e) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {
            if (p + 4 > t.size()) throw std::runtime_error("json: bad \\u escape");
            unsigned cp = static_cast<unsigned>(std::strtoul(t.substr(p, 4).c_str(), nullptr, 16));
            p += 4;
            if (cp < 0x80) {
              out += static_cast<char>(cp);
            } else if (cp < 0x800) {
              out += static_cast<char>(0xC0 | (cp >> 6));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
              out += static_cast<char>(0xE0 | (cp >> 12));
              out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            }
            break;
          }
          default: throw std::runtime_error("json: bad escape");
        }
        continue;
      }
      out += c;
    }
    throw std::runtime_error("json: unterminated string");
  }
  static Json parseNumber(const std::string& t, size_t& p) {
    size_t start = p;
    if (p < t.size() && (t[p] == '-' || t[p] == '+')) ++p;
    bool isReal = false;
    while (p < t.size() && ((t[p] >= '0' && t[p] <= '9') || t[p] == '.' || t[p] == 'e' || t[p] == 'E' ||
                            t[p] == '-' || t[p] == '+')) {
      if (t[p] == '.' || t[p] == 'e' || t[p] == 'E') isReal = true;
      ++p;
    }
    if (p == start) throw std::runtime_error("json: expected number");
    std::string tok = t.substr(start, p - start);
    char* end = nullptr;
    if (isReal) {
      double d = std::strtod(tok.c_str(), &end);
      if (end == tok.c_str()) throw std::runtime_error("json: bad number");
      return of(d);
    }
    long long v = std::strtoll(tok.c_str(), &end, 10);
    if (end == tok.c_str()) throw std::runtime_error("json: bad number");
    return of(v);
  }
};

} // namespace cnnbuddy
