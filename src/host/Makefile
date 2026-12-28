ROOT := ../..
BUILD ?= $(ROOT)/build/host
override CPPFLAGS += -I$(ROOT)/include -I.
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP

.PHONY: all test
all: $(BUILD)/libmflashkv_host.so

$(BUILD):
	mkdir -p $@

$(BUILD)/libmflashkv_host.so: host.cc | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -shared $< $(LDLIBS) -o $@

$(BUILD)/test_host_queue: $(ROOT)/tests/host/queue.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

$(BUILD)/test_host_scatter: $(ROOT)/tests/host/scatter.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -pthread $(LDFLAGS) $< $(LDLIBS) -o $@

test: all $(BUILD)/test_host_queue $(BUILD)/test_host_scatter
	$(BUILD)/test_host_queue
	$(BUILD)/test_host_scatter

-include $(BUILD)/*.d
