// CNNbuddy native engine CLI: JSON on stdin, JSON on stdout.
//   echo '{"op":"version"}' | ./cnnbuddy
// Used by native/web/server.js (the browser window) and by
// scripts/check_simulators.py (the three-way shape parity harness).
#include <cstdio>
#include <iostream>
#include <string>

#include "../engine.hpp"

int main() {
  std::string input;
  {
    std::string line;
    while (std::getline(std::cin, line)) {
      input += line;
      input += '\n';
    }
  }
  if (input.find_first_not_of(" \t\r\n") == std::string::npos) {
    std::cout << "{\"ok\":false,\"reason\":\"empty request — pipe a JSON object with an \\\"op\\\" field\"}\n";
    return 2;
  }
  cnnbuddy::Json resp;
  try {
    cnnbuddy::Json req = cnnbuddy::Json::parse(input);
    cnnbuddy::TrainLog log;
    if (req.getBool("stream")) {
      log = [](const std::string& line) {
        cnnbuddy::Json p;
        p.set("progress", cnnbuddy::Json::of(line));
        std::cout << p.dump() << std::endl; // NDJSON: progress lines, then the final object
      };
    }
    resp = cnnbuddy::runEngine(req, log);
  } catch (const std::exception& e) {
    resp = cnnbuddy::Json::makeObj();
    resp.set("ok", cnnbuddy::Json::of(false));
    resp.set("reason", cnnbuddy::Json::of(std::string("bad request: ") + e.what()));
    std::cout << resp.dump() << "\n";
    return 2;
  }
  std::cout << resp.dump() << "\n";
  return 0;
}
