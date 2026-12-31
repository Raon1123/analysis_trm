"""Score every candidate once on the sealed set, by the rules of PROTOCOL.md.

python score_all.py freeze                 writes CANDIDATES.json: SHA-256 of all 36 networks and of score.py, softnet.py
python score_all.py score SEALED.npz       checks both hashes, then writes RESULT.json (refuses if it exists)
python score_all.py dry-run FAKE.npz       same code path on throwaway data, prints only, writes nothing
"""
import hashlib, json, pathlib, sys, time
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
TRAIN = HERE.parent / "train"
sys.path.insert(0, str(TRAIN))
from score import load  # noqa: E402

LIMIT = {("symA", 1): 2, ("symA", 2): 5, ("symA", 3): 14, ("posA", 1): 2, ("posA", 2): 4, ("posA", 3): 8}
CELLS = [(arm, L, k, s) for (arm, L), lim in LIMIT.items() for k in (lim, lim + 1) for s in (0, 1, 2)]
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
name = lambda c: f"{c[0]}_L{c[1]}_k{c[2]}_seed{c[3]}"


def hashes():
    files = {f"candidates/{name(c)}/{f}": sha(TRAIN / "candidates" / name(c) / f) for c in CELLS for f in ("state.pt", "config.json")}
    return {**files, "score.py": sha(TRAIN / "score.py"), "softnet.py": sha(TRAIN / "softnet.py")}


def power(sigma, k):
    out = np.tile(np.arange(sigma.shape[1]), (len(sigma), 1))
    for _ in range(k):
        out = np.take_along_axis(sigma, out, 1)
    return out


def score(data, cells):
    rows = []
    for arm, L, k, s in cells:
        f = load(str(TRAIN / "candidates" / name((arm, L, k, s))))
        assert f.config["k"] == k and f.config["seed"] == s, "candidate does not match its name"
        sets = {}
        for key in sorted(a for a in data.files if a != "seed"):
            right = f(torch.from_numpy(data[key])).numpy() == power(data[key], k)
            sets[key] = dict(tokens=float(right.mean()), permutations=float(right.all(1).mean()))
        at_limit = k == LIMIT[arm, L]
        cyc = [v for a, v in sets.items() if a.startswith("cycle")]
        ok = all(v["tokens"] >= .99 for v in sets.values()) if at_limit else \
            all(v["tokens"] <= .5 and v["permutations"] == 0 for v in cyc)
        rows.append(dict(keys=arm, L=L, k=k, seed=s, at_limit=at_limit, passed=bool(ok), sets=sets))
        print(name((arm, L, k, s)), "PASS" if ok else "FAIL", {a: round(v["tokens"], 4) for a, v in sets.items()}, flush=True)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(3)
    mode = sys.argv[1]
    if mode == "freeze":
        assert not (HERE / "CANDIDATES.json").exists()
        json.dump(hashes(), open(HERE / "CANDIDATES.json", "w"), indent=1)
        print(len(CELLS), "candidates frozen")
    elif mode == "dry-run":
        score(np.load(sys.argv[2]), [c for c in CELLS if (TRAIN / "candidates" / name(c) / "state.pt").exists()][::5])
    elif mode == "score":
        out = HERE / "RESULT.json"
        assert not out.exists(), "already scored"
        assert sha(sys.argv[2]) == json.load(open(HERE / "COMMITMENT.json"))["sha256"], "sealed file changed"
        assert hashes() == json.load(open(HERE / "CANDIDATES.json")), "a candidate changed after the freeze"
        out.write_text('{"status": "started"}')   # a crash still counts as the one scoring
        rows = score(np.load(sys.argv[2]), CELLS)
        claim = {f"{a} L={L}": all(r["passed"] for r in rows if (r["keys"], r["L"]) == (a, L)) for a, L in LIMIT}
        json.dump(dict(scored_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), passed=sum(r["passed"] for r in rows),
                       of=len(rows), row_passes=claim, candidates=rows), open(out, "w"), indent=1)
        print("passed", sum(r["passed"] for r in rows), "of", len(rows), claim)
