CXX = g++
CXXFLAGS = -std=c++17 -O3 -march=native -Wall -Wextra -pthread
all: all10 big test_core
%: %.cpp core.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<
clean:
	rm -f all10 big test_core
.PHONY: all clean
