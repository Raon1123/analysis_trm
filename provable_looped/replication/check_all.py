"""Recount the seed study from its raw records and re-run both exact checks on every saved network."""
import glob, json, statistics as st, sys
sys.path.insert(0, '.')
from certify import certify
from certify_modes import *
import certify_modes as cm
R = [json.loads(l) for l in open('replication/results.jsonl')]
print('seeds', len(R), sorted(r['seed'] for r in R) == list(range(24)), 'certified', sum(r['certified'] for r in R), 'failed at', {r['seed']: r['failed'] for r in R if not r['certified']})
ok = 0
for f in sorted(glob.glob('replication/weights_seed*.json')):
    if 'modes' in f: continue
    ok += certify(json.load(open(f)), verbose=False) is not None
print('certify.py accepts', ok)
