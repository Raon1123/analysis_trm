"""Round 3 (one-layer width): score every candidate once on the third sealed set, by the rules of PROTOCOL_R3.md.

python score_all_r3.py freeze                     writes CANDIDATES_R3.json: SHA-256 of all networks and of the code that runs them
python score_all_r3.py score SEALED.npz           checks both hashes, then writes RESULT_R3.json (refuses if it exists)
python score_all_r3.py dry-run FAKE.npz DIR       same code path on throwaway data and networks, prints only, writes nothing
"""
import hashlib, json, pathlib, sys, time
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
WIDTH, REPO = HERE.parent / "width", HERE.parent.parent
sys.path[:0] = [str(WIDTH), str(HERE.parent / "train")]
from train_b import Model_ACTV2, forward, repo_config  # noqa: E402

CELLS = [tuple(map(int, l.split())) for l in open(WIDTH / "r3.txt")]   # n d k seed
WIDE = {14: 32, 18: 48, 22: 64, 28: 88}
CODE = [HERE / "score_all_r3.py", HERE.parent / "train" / "train_b.py", WIDTH / "r3.txt",
        *sorted((REPO / "models").glob("*.py")), REPO / "models/recursive_reasoning/transformers_baseline.py"]
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
name = lambda c: "n{}_d{}_k{}_seed{}".format(*c)
role = lambda n, d, k: "k=2 control" if k == 2 else "predicted to work" if d == WIDE[n] else "predicted to fail"


def hashes():
    files = {f"{name(c)}/{f}": sha(WIDTH / "candidates_r3" / name(c) / f) for c in CELLS for f in ("state.pt", "config.json")}
    return {**files, **{str(p.relative_to(REPO)): sha(p) for p in CODE}}


def power(sigma, k):
    out = np.tile(np.arange(sigma.shape[1]), (len(sigma), 1))
    for _ in range(k):
        out = np.take_along_axis(sigma, out, 1)
    return out


@torch.no_grad()
def score(data, cells, folder):
    rows = []
    for c in cells:
        n, d, k, s = c
        cfg = json.load(open(folder / name(c) / "config.json"))
        assert (cfg["n"], cfg["d"], cfg["k"], cfg["seed"]) == c, "candidate does not match its name"
        model = Model_ACTV2(repo_config(n, 1, d, cfg["cfg"]["heads"], 1.5 * cfg["cfg"]["inner"] / d))
        model.load_state_dict(torch.load(folder / name(c) / "state.pt", weights_only=True))
        sets = {}
        for kind in ("cycle", "random"):
            x = data[f"{kind}_n{n}"]
            right = forward(model, torch.from_numpy(x)).argmax(-1).numpy() == power(x, k)
            sets[kind] = dict(tokens=float(right.mean()), permutations=float(right.all(1).mean()))
        rows.append(dict(n=n, d=d, k=k, seed=s, role=role(n, d, k), stop=cfg["stop"], works=sets["cycle"]["tokens"] >= .99, sets=sets))
        print(name(c), rows[-1]["role"], cfg["stop"], round(sets["cycle"]["tokens"], 4), round(sets["random"]["tokens"], 4), flush=True)
    return rows


def verdict(rows):
    out = {}
    for n, d, k in sorted({(r["n"], r["d"], r["k"]) for r in rows}):
        mine = [r for r in rows if (r["n"], r["d"], r["k"]) == (n, d, k)]
        works = sum(r["works"] for r in mine)
        out[f"n={n} d={d} k={k}"] = dict(role=mine[0]["role"], works=works, of=len(mine),
                                         passed=(works <= 2) if mine[0]["role"] == "predicted to fail" else (works >= 3))
    return out


if __name__ == "__main__":
    torch.set_num_threads(3)
    mode = sys.argv[1]
    if mode == "freeze":
        assert not (HERE / "CANDIDATES_R3.json").exists()
        json.dump(hashes(), open(HERE / "CANDIDATES_R3.json", "w"), indent=1)
        print(len(CELLS), "candidates frozen")
    elif mode == "dry-run":
        folder = pathlib.Path(sys.argv[3])
        rows = score(np.load(sys.argv[2]), [c for c in CELLS if (folder / name(c) / "state.pt").exists()], folder)
        print(json.dumps(verdict(rows), indent=1))
    elif mode == "score":
        out = HERE / "RESULT_R3.json"
        assert not out.exists(), "already scored"
        assert sha(sys.argv[2]) == json.load(open(HERE / "COMMITMENT_R3.json"))["sha256"], "sealed file changed"
        assert hashes() == json.load(open(HERE / "CANDIDATES_R3.json")), "a candidate or the code changed after the freeze"
        out.write_text('{"status": "started"}')   # a crash still counts as the one scoring
        rows = score(np.load(sys.argv[2]), CELLS, WIDTH / "candidates_r3")
        v = verdict(rows)
        json.dump(dict(scored_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), cells_passed=sum(x["passed"] for x in v.values()),
                       of=len(v), cells=v, candidates=rows), open(out, "w"), indent=1)
        print(json.dumps(v, indent=1))
