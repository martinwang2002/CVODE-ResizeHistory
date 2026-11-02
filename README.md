# CVodeResizeHistory

This repo investigates the behavior of CVODE when the number of equations changes over time, specifically focusing on `CVodeResizeHistory`.

For the code, please find `src/main.cpp` and `src/CMakeLists.txt`.

## Build, run, check and plot

```bash
git submodule update --init
cmake -S . -B build && cmake --build build
for m in full zero exact; do ./build/src/main $m > $m.txt; done   # also writes history_<mode>.csv
python3 scripts/check_output.py full.txt zero.txt exact.txt        # PASS/FAIL against the exact solution
pip install numpy matplotlib
python3 scripts/plot_history.py history_full.csv history_zero.csv history_exact.csv
```

`plot_history.py` saves `history_<mode>.png` (solution vs exact, error, step
size, order and number of equations over time) and `compare_modes.png`.
