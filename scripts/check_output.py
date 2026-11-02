#!/usr/bin/env python3
"""
Check the output of src/main.cpp against the analytic solution.

Usage:
    ./build/src/main zero | python3 scripts/check_output.py
    python3 scripts/check_output.py full.txt zero.txt exact.txt

Checks, per run:
  1. Resize log is self-consistent (sizes chain, size == number of ids).
  2. The ids after each resize equal the analytic active set G_k(t) > EPSILON.
  3. Every analytic on/off crossing in (T0, TF) triggers a resize, and the
     resize happens at or after the crossing (reports the lag).
  4. The printed "exact" column matches G_k(TF) recomputed here.
  5. The final error is within a small multiple of the tolerances.
  6. Components dropped by TF really are below EPSILON (what dropping costs).
With several runs, it also compares the final values between runs.

Only the standard library is used. Keep the constants below in sync with
src/main.cpp.
"""

import math
import os
import re
import sys

# ---- must match src/main.cpp ------------------------------------------------
PARAMS = [  # (amplitude, mean, stddev)
    (10.0, 0.0, 10.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.5), (1.0, 2.0, 1.0),
    (1.0, 3.0, 0.5), (1.0, 10.0, 5.0), (1.0, -5.0, 1.0),
]
EPSILON = 1e-3
T0, TF = -10.0, 10.0
RTOL, ATOL = 1e-6, 1e-10
QMAX = 5
# -----------------------------------------------------------------------------

ERR_FACTOR = 10.0   # allowed global error, in units of (RTOL*|y| + ATOL)
ID_TOL = 1e-12      # skip set checks this close to a crossing (round-off)

RESIZE_RE = re.compile(
    r"t\s*=\s*(\S+)\s+q\s*=\s*(\d+)\s+resize\s+(\d+)\s*->\s*(\d+)\s+ids:\s*(.*)")
MODE_RE = re.compile(
    r"mode = (\w+), t = (\S+), steps = (\d+), rhs evals = (\d+), "
    r"err test fails = (\d+), resizes = (\d+)")
ROW_RE = re.compile(r"^\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")


def gauss(k, t):
    a, m, s = PARAMS[k]
    z = (t - m) / s
    return a * math.exp(-0.5 * z * z)


def active_set(t):
    return [k for k in range(len(PARAMS)) if gauss(k, t) > EPSILON]


def crossings():
    """(time, id, 'on'/'off') for every G_k(t) == EPSILON in (T0, TF)."""
    out = []
    for k, (a, m, s) in enumerate(PARAMS):
        if a <= EPSILON:
            continue
        d = s * math.sqrt(2.0 * math.log(a / EPSILON))
        for t, kind in ((m - d, "on"), (m + d, "off")):
            if T0 < t < TF:
                out.append((t, k, kind))
    return sorted(out)


def near_crossing(t):
    return any(abs(t - c) < ID_TOL * max(1.0, abs(c)) for c, _, _ in crossings())


def parse(text):
    run = {"resizes": [], "final": {}, "stats": None}
    for line in text.splitlines():
        m = RESIZE_RE.search(line)
        if m:
            run["resizes"].append({
                "t": float(m.group(1)), "q": int(m.group(2)),
                "old": int(m.group(3)), "new": int(m.group(4)),
                "ids": [int(x) for x in m.group(5).split()],
            })
            continue
        m = MODE_RE.search(line)
        if m:
            run["stats"] = {
                "mode": m.group(1), "t": float(m.group(2)),
                "steps": int(m.group(3)), "rhs": int(m.group(4)),
                "etf": int(m.group(5)), "nresize": int(m.group(6)),
            }
            continue
        m = ROW_RE.match(line)
        if m and run["stats"] is not None:
            run["final"][int(m.group(1))] = (float(m.group(2)),
                                             float(m.group(3)),
                                             float(m.group(4)))
    return run


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            self.failures += 1

    def info(self, msg):
        print(f"  [info] {msg}")


def check_run(name, run, rep):
    st = run["stats"]
    print(f"\n=== {name}: mode = {st['mode'] if st else '?'} ===")
    rep.check(st is not None, "found the summary line")
    if st is None:
        return
    rs = run["resizes"]

    # 1. Resize log consistency
    size = len(active_set(T0)) if st["mode"] != "full" else len(PARAMS)
    ok = True
    for r in rs:
        if r["old"] != size or r["new"] != len(r["ids"]) \
           or r["ids"] != sorted(set(r["ids"])) or not 1 <= r["q"] <= QMAX:
            ok = False
            print(f"         bad resize entry at t = {r['t']}: {r}")
        size = r["new"]
    rep.check(ok, f"resize log is consistent ({len(rs)} resizes, "
                  f"initial size {len(active_set(T0))})")
    rep.check(len(rs) == st["nresize"], "resize count matches summary line")

    if st["mode"] == "full":
        rep.check(not rs, "full mode never resizes")
        final_ids = list(range(len(PARAMS)))
    else:
        # 2. Ids after each resize == analytic active set at that time
        bad = [r for r in rs
               if not near_crossing(r["t"]) and r["ids"] != active_set(r["t"])]
        for r in bad:
            print(f"         t = {r['t']}: ids {r['ids']} but analytic "
                  f"active set is {active_set(r['t'])}")
        rep.check(not bad, "ids after every resize match G_k(t) > EPSILON")

        # 3. Every crossing triggers the first resize at or after it
        missed, lags = [], []
        for c, k, kind in crossings():
            after = [r for r in rs if r["t"] >= c]
            if not after or (k in after[0]["ids"]) != (kind == "on"):
                missed.append((c, k, kind))
            else:
                lags.append((after[0]["t"] - c, c, k, kind))
        for c, k, kind in missed:
            print(f"         crossing not handled: id {k} turns {kind} "
                  f"at t = {c:.5f}")
        rep.check(not missed, f"all {len(crossings())} on/off crossings in "
                              f"({T0}, {TF}) triggered a resize")
        if lags:
            lag, c, k, kind = max(lags)
            rep.info(f"largest delay between crossing and resize: {lag:.4f} "
                     f"(id {k} turns {kind} at t = {c:.5f}); a resize can only "
                     f"happen at the end of a step")
        final_ids = rs[-1]["ids"] if rs else active_set(T0)

    # 4-5. Final values
    fin = run["final"]
    rep.check(sorted(fin) == sorted(final_ids),
              f"final table has the expected ids {sorted(final_ids)}")
    rep.check(abs(st["t"] - TF) <= 1e-12 * abs(TF), f"reached TF = {TF}")
    exact_ok, worst = True, (0.0, None)
    for k, (y, ex_printed, err_printed) in sorted(fin.items()):
        ex = gauss(k, st["t"])
        if abs(ex - ex_printed) > 1e-13 * max(1.0, abs(ex)):
            exact_ok = False
            print(f"         id {k}: printed exact {ex_printed} != {ex}")
        err = abs(y - ex)
        ratio = err / (RTOL * abs(ex) + ATOL)
        worst = max(worst, (ratio, k))
        print(f"         id {k}: y = {y:.15e}  err = {err:.3e}  "
              f"err/(rtol|y|+atol) = {ratio:.3g}")
    rep.check(exact_ok, "printed exact values match G_k(TF)")
    rep.check(worst[0] <= ERR_FACTOR,
              f"final error <= {ERR_FACTOR:g} x (rtol|y|+atol) "
              f"(worst {worst[0]:.3g} for id {worst[1]})")

    # 6. What dropping costs: exact value of components not integrated at TF
    dropped = [k for k in range(len(PARAMS)) if k not in fin]
    if dropped:
        worst_drop = max(gauss(k, st["t"]) for k in dropped)
        rep.check(worst_drop < EPSILON,
                  f"dropped ids {dropped} are below EPSILON at TF "
                  f"(largest exact value {worst_drop:.3e})")


def compare_runs(runs, rep):
    print("\n=== comparison between runs ===")
    for name, run in runs:
        st = run["stats"]
        if st:
            print(f"  {name:>20}: mode {st['mode']:>5}, steps {st['steps']:4d},"
                  f" rhs {st['rhs']:5d}, err test fails {st['etf']:3d},"
                  f" resizes {st['nresize']:2d}")
    ref_name, ref = runs[0]
    for name, run in runs[1:]:
        common = sorted(set(ref["final"]) & set(run["final"]))
        worst = 0.0
        for k in common:
            y0, y1 = ref["final"][k][0], run["final"][k][0]
            worst = max(worst, abs(y0 - y1) / (RTOL * abs(y0) + ATOL))
        rep.check(worst <= ERR_FACTOR,
                  f"{name} vs {ref_name}: final values agree on ids {common} "
                  f"(max diff {worst:.3g} x (rtol|y|+atol))")


def main():
    if len(sys.argv) > 1:
        runs = []
        for path in sys.argv[1:]:
            with open(path) as f:
                runs.append((os.path.basename(path), parse(f.read())))
    else:
        runs = [("stdin", parse(sys.stdin.read()))]

    rep = Report()
    for name, run in runs:
        check_run(name, run, rep)
    if len(runs) > 1:
        compare_runs(runs, rep)

    print(f"\n{'ALL CHECKS PASSED' if rep.failures == 0 else f'{rep.failures} CHECK(S) FAILED'}")
    return 0 if rep.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
