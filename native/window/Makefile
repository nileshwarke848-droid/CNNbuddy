# CNNbuddy native window — X11 desktop window + headless PNG self-test.
# Links the core engine objects directly (same language, no subprocess) and
# the system's libX11.so.6 (hand-declared ABI in x11_min.hpp — no dev headers
# needed). When no libX11 exists at all, the window builds headless-only and
# prints a pointer to the browser fallback.
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -pthread -I../core
BUILD    := ../build

CORE_OBJS := $(BUILD)/shapes.o $(BUILD)/trainer.o $(BUILD)/export_py.o \
             $(BUILD)/dataset.o $(BUILD)/engine.o
HDRS := $(wildcard *.hpp) $(wildcard ../core/*.hpp)

# Find the runtime X11 library with a link probe (works without libx11-dev:
# -l:libX11.so.6 finds the versioned soname directly). Falls back to -lX11,
# else builds headless-only.
X11_PROBE := extern "C" void* XOpenDisplay(const char*); int main(){return XOpenDisplay(0)?0:1;}
X11LIB := $(shell printf '%s' '$(X11_PROBE)' | $(CXX) -x c++ - -o /dev/null -l:libX11.so.6 2>/dev/null && echo -l:libX11.so.6)
ifeq ($(X11LIB),)
  X11LIB := $(shell printf '%s' '$(X11_PROBE)' | $(CXX) -x c++ - -o /dev/null -lX11 2>/dev/null && echo -lX11)
endif
ifeq ($(X11LIB),)
  X11FLAGS := -DCNNBUDDY_HEADLESS_ONLY
  X11LIB :=
else
  X11FLAGS :=
endif

all: $(BUILD)/cnnbuddy-window

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/cnnbuddy-window: main.cpp ui.cpp canvas_memory.cpp $(CORE_OBJS) $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(X11FLAGS) main.cpp ui.cpp canvas_memory.cpp $(CORE_OBJS) $(X11LIB) -o $@

# Headless proof: renders the real layout code to a PNG (no display needed).
selftest: $(BUILD)/cnnbuddy-window
	$(BUILD)/cnnbuddy-window --selftest --out $(BUILD)/selftest.png

clean:
	rm -f $(BUILD)/cnnbuddy-window

.PHONY: all selftest clean
