# CNNbuddy native core — build with nothing but a C++17 compiler and make.
#   make          → ../build/cnnbuddy (engine CLI) + ../build/cnnbuddy-test
#   make test     → run the unit tests
# No network, no package manager, no vendored third-party code.
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -pthread
BUILD    := ../build

OBJS := $(BUILD)/shapes.o $(BUILD)/trainer.o $(BUILD)/export_py.o $(BUILD)/dataset.o $(BUILD)/engine.o
HDRS := $(wildcard *.hpp)

all: $(BUILD)/cnnbuddy $(BUILD)/cnnbuddy-test

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: %.cpp $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/cnnbuddy: cli/main.cpp $(OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) cli/main.cpp $(OBJS) -o $@

$(BUILD)/cnnbuddy-test: tests.cpp $(OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) tests.cpp $(OBJS) -o $@

test: $(BUILD)/cnnbuddy-test
	$(BUILD)/cnnbuddy-test

clean:
	rm -f $(OBJS) $(BUILD)/cnnbuddy $(BUILD)/cnnbuddy-test

.PHONY: all test clean
