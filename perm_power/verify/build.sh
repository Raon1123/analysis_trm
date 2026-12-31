#!/bin/sh
# -frounding-math and -ffp-contract=off are required for soundness (see interval.hpp)
cd "$(dirname "$0")" && g++ -std=c++17 -O3 -march=native -frounding-math -ffp-contract=off -fno-fast-math -Wall -Wno-psabi -Wno-misleading-indentation -Wno-maybe-uninitialized -pthread -o "${1:-checker}" checker.cpp
