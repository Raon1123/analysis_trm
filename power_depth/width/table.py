"""python table.py FILE.jsonl ... : held-out n-cycle token accuracy (%) per seed, and W(n, k) by the rule in PLAN.md.
Letter after each number: s solved, p plateau, c stopped at the step cap (not settled if below 99)."""
import json, sys
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    cell = {}
    for r in rows:
        assert (r["n"], r["d"], r["k"], r["seed"]) not in {(*key, s) for key, v in cell.items() for s in v}, "duplicate run"
        cell.setdefault((r["n"], r["d"], r["k"]), {})[r["seed"]] = r
    print(f"\n{path}: {len(rows)} runs")
    for k in sorted({key[2] for key in cell}):
        for n in sorted({key[0] for key in cell if key[2] == k}):
            mine = {d: v for (m, d, q), v in sorted(cell.items()) if (m, q) == (n, k)}
            ok = [d for d, v in mine.items() if sum(r["cycle"][0] >= 0.99 for r in v.values()) >= 2]
            text = "  ".join(f"d={d}: " + "/".join(f"{100 * v[s]['cycle'][0]:.1f}{v[s]['stop'][0]}" for s in sorted(v)) for d, v in mine.items())
            print(f"k={k} n={n:2d}  W={min(ok) if ok else '-':>3}  {text}")
