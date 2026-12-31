"""Recompute round 2 after the opening: a second forward pass, written in numpy and float64, on the opened sealed set.

For each candidate and set: share of right tokens under plain argmax, and share of tokens whose right name beats every other
name by more than 1e-6 ("strict"). Past the limit the theorem says the names out of reach are exactly tied, so strict = 0 on
long cycles; what plain argmax scores there is decided by rounding. Changes nothing in RESULT_R2.json.
python recheck_r2.py [ROWS_AT_128]      writes RECHECK_R2.json
"""
import json, pathlib, sys
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
NETS = HERE.parent / "train" / "candidates_r2"


def forward(p, cfg, sigma):
    n, c = len(sigma), cfg["c"]
    pos = np.zeros((n, n, c)); pos[np.arange(n), np.arange(n)] = p["pos"]
    X = pos + p["bias"]
    X[np.arange(n), sigma] += p["tok"]
    for l in range(cfg["L"]):
        key, new = (pos if cfg["pos_keys"] else X), X.copy()
        for h in range(cfg["h"]):
            q, k = (X @ p["Q"][l, h].T).reshape(n, -1), (key @ p["K"][l, h].T).reshape(n, -1)
            a = q @ k.T
            a = np.exp(a - a.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
            new += np.tensordot(a, X, (1, 0)) @ p["V"][l, h].T
        X = new + np.maximum(new @ p["W1"][l].T + p["b1"][l], 0) @ p["W2"][l].T
    return X @ p["out"]


def main():
    rows128 = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    data, out = np.load(HERE / "opened_sealed_r2.npz"), {}
    for r in json.load(open(HERE / "RESULT_R2.json"))["candidates"]:
        name = f"{r['keys']}_L{r['L']}_k{r['k']}_seed{r['seed']}"
        p = {k: v.double().numpy() for k, v in torch.load(NETS / name / "state.pt", weights_only=True).items()}
        cfg, res = json.load(open(NETS / name / "config.json"))["net"], {}
        for key in r["sets"]:
            S = data[key][:rows128] if key.endswith("128") else data[key]
            plain = strict = 0
            for s in S:
                n = len(s); want = np.arange(n)
                for _ in range(r["k"]):
                    want = s[want]
                z = forward(p, cfg, s)
                right = z[np.arange(n), want].copy()
                plain += (z.argmax(1) == want).mean()
                z[np.arange(n), want] = -np.inf
                strict += (right - z.max(1) > 1e-6).mean()
            res[key] = dict(rows=len(S), plain=plain / len(S), strict=strict / len(S), scored=r["sets"][key]["tokens"])
        out[name] = res
        print(name, {k: (round(v["plain"], 4), round(v["strict"], 4), round(v["scored"], 4)) for k, v in res.items()}, flush=True)
    json.dump(out, open(HERE / "RECHECK_R2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
