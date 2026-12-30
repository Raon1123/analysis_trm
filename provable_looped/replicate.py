"""Run pipeline.py on many seeds and record every one of them, successes and failures alike.

    python3 replicate.py --first 0 --last 23 --jobs 2

Writes one line per seed to <dir>/results.jsonl, and <dir>/weights_seed<k>.json for each seed that certifies.
Two checks are added to the pipeline's own record: the rounded network is run in float64 on fresh permutations
far larger than those trained on, and its certified states are read off to say what each channel stores.

    python3 replicate.py --wide      afterwards: seeds that failed only at certify.py are tried with the wider
certify_modes.py. Their record gains a "wide" entry (certified stays false); weights go to weights_seed<k>_modes.json."""
import argparse, itertools, json, os, subprocess, sys, torch
from concurrent.futures import ThreadPoolExecutor
from data import batch
from certify import quantise, to_json
from certify_modes import certify_modes
from model import LoopedTransformer
from pipeline import GRID

HERE = os.path.dirname(os.path.abspath(__file__)); CELLS = list(itertools.product((-1, 1), repeat=3))      # (a, p, r)
name = lambda s: ''.join('+' if t > 0 else '-' for t in s)


def load(w):
    h = w['heads'][0]; S = w['S']; m = LoopedTransformer(w['c'], 1, len(h['Q']), len(h['V']), len(w['W1']))
    sd = {k: torch.tensor(w[k]) for k in ('E', 'e0', 'D', 'W1', 'c1', 'W2', 'c2')} | {k: torch.tensor(h[k])[None] for k in 'QKVO'}
    m.load_state_dict({**sd, 'U': torch.tensor(w['U'])[None], 'u0': torch.tensor([w['u0']])}); m.double()
    for q in m.parameters(): q.data /= S
    return m


@torch.no_grad()
def errors(w, n=1024, W=20, T=20, B=4, reps=4):
    """Wrong tokens on random permutations of n items with W-bit addresses and T-digit exponents."""
    g = torch.Generator().manual_seed(1); m = load(w); bad = 0
    for _ in range(reps):
        b = batch(B, n, T, W, g, dense=.5); bad += int((m(b['a'].double(), b['s'].double(), b['bits']) * b['y'] <= 0).any(-1).sum())
    return bad, B * n * reps


def describe(w, phi):
    """Which of a (own address), p (current square), r (partial answer) each part of the head and state depends on."""
    S = w['S']; x = {s: torch.tensor(phi[name(s)], dtype=torch.double) for s in CELLS}; h = {k: torch.tensor(v, dtype=torch.double) / S for k, v in w['heads'][0].items()}
    def uses(f):               # f: cell -> vector; the letters whose flip can change it
        flip = lambda s, i: tuple(-t if j == i else t for j, t in enumerate(s))
        return ''.join(l for i, l in enumerate('apr') if any((f(s) - f(flip(s, i))).abs().max() > 1e-9 for s in CELLS))
    chan = []
    for c in range(w['c']):
        v = [int(x[s][c]) for s in CELLS]; u = uses(lambda s: x[s][c:c + 1])
        pure = {l: [s[i] for s in CELLS] for i, l in enumerate('apr')}
        chan.append(next((sgn + l for l, t in pure.items() for sgn, k in (('', 1), ('-', -1)) if v == [k * z for z in t]), f'f({",".join(u)})' if u else 'const'))
    return dict(query=uses(lambda s: h['Q'] @ x[s]), key=uses(lambda s: h['K'] @ x[s]), value=uses(lambda s: h['O'] @ (h['V'] @ x[s])),
                value_rows=[uses(lambda s: h['V'][i:i + 1] @ x[s]) for i in range(len(h['V']))], channels=chan)


def one(seed, a):
    out = f'{HERE}/runs/{a.tag}_{seed}'; js = out + '_weights.json'
    if os.path.exists(js): os.remove(js)
    with open(out + '.log', 'w') as f: subprocess.run([sys.executable, HERE + '/pipeline.py', '--seed', str(seed), '--out', out], stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    last = open(out + '.log').read().strip().splitlines()[-1]
    try: rec = json.loads(last)
    except ValueError: return dict(seed=seed, certified=False, failed='crash', why=last)
    if rec['certified']:
        w = json.load(open(js)); json.dump(w, open(f'{a.dir}/weights_seed{seed}.json', 'w'), indent=1)
        rec['errors'], rec['tokens'] = errors(w); rec.update(describe(w, rec['phi']))
    return rec


def wide(a):
    recs = [json.loads(l) for l in open(a.dir + '/results.jsonl')]
    for rec in recs:
        if rec.get('failed') != 'certificate': continue
        sd = torch.load(f"{HERE}/runs/{a.tag}_{rec['seed']}_pruned.pt")['sd']; rec['wide'] = dict(certified=False)
        for S in GRID:
            q, mv = quantise(sd, S); w = to_json(q, S); c = certify_modes(w)
            if isinstance(c, str) or c['max_W'] < 20: rec['wide']['why'] = c if isinstance(c, str) else f"max_W {c['max_W']}"; continue
            json.dump(w, open(f"{a.dir}/weights_seed{rec['seed']}_modes.json", 'w'), indent=1); e, n = errors(w)
            rec['wide'] = dict(certified=True, S=S, moved=max(v.max().item() for v in mv.values()), nonzero=sum(int((v != 0).sum()) for v in q.values()), gap=str(c['gap']), spread=str(c['spread']),
                               delta=str(c['delta']), max_W=c['max_W'], start=c['modes'][0], next_mode=c['to'], errors=e, tokens=n, modes=[describe(w, M) for M in c['modes'] if len(M) == 8]); break
        print(rec['seed'], {k: rec['wide'].get(k) for k in ('certified', 'S', 'nonzero', 'max_W', 'next_mode', 'why')}, [d['channels'] for d in rec['wide'].get('modes', [])], rec['wide'].get('start'))
    with open(a.dir + '/results.jsonl', 'w') as f: f.writelines(json.dumps(r) + '\n' for r in recs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--first', type=int, default=0); p.add_argument('--last', type=int, default=23)
    p.add_argument('--jobs', type=int, default=2); p.add_argument('--dir', default=HERE + '/replication'); p.add_argument('--tag', default='rep'); p.add_argument('--wide', action='store_true')
    a = p.parse_args(); torch.set_num_threads(1); os.makedirs(a.dir, exist_ok=True); os.makedirs(HERE + '/runs', exist_ok=True)
    if a.wide: wide(a); raise SystemExit
    with ThreadPoolExecutor(a.jobs) as ex, open(a.dir + '/results.jsonl', 'w') as f:
        for rec in ex.map(lambda s: one(s, a), range(a.first, a.last + 1)):
            f.write(json.dumps(rec) + '\n'); f.flush(); print(rec['seed'], rec['certified'], rec.get('failed'), rec.get('seconds'), flush=True)
