import json, sys, torch, hashlib
from certify import quantise, to_json, certify
sd = torch.load(sys.argv[1])['sd']; S = int(sys.argv[2]); q, mv = quantise(sd, S); w = to_json(q, S); cert = certify(w); assert cert
json.dump(w, open('weights/weights.json', 'w'), indent=1)
rows = [dict(matrix=k, index=list(map(int, i)), trained=round(sd[k][tuple(i)].item(), 6), rounded=q[k][tuple(i)].item() / S, moved=round(mv[k][tuple(i)].item(), 6))
        for k in sd for i in (sd[k] != 0).nonzero().tolist()]
allm = [r['moved'] for r in rows]
json.dump(dict(S=S, parameters=sum(v.numel() for v in sd.values()), nonzero_before=len(rows), nonzero_after=sum(int((v != 0).sum()) for v in q.values()),
               max_moved=max(allm), mean_moved=sum(allm) / len(allm), weights=rows), open('weights/rounding.json', 'w'), indent=1)
print(hashlib.sha256(open('weights/weights.json', 'rb').read()).hexdigest(), max(allm), sum(allm) / len(allm), len(rows), cert['gap'], cert['delta'], cert['max_W'])
