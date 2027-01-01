"""Quick float32 look at a checkpoint, rounded to 1/den: accuracy after 1..K loops, harder names, larger n."""
import sys, torch
from model import *
c = torch.load(sys.argv[1]); den = int(sys.argv[2]); m = Block(**c['cfg']); m.load_state_dict(c['sd']); m.requires_grad_(False)
for w in m.parameters(): w.copy_((w * den).round() / den)
torch.manual_seed(7); torch.set_num_threads(1)
for n, b, near in ((10, 100, .5), (100, 10, .5), (1000, 1, 0.)):
    ids, sg, kb = batch(b, n, m.B, m.K, near, 0.)
    if n == 1000: ids = torch.arange(n)[None]
    x, y = m.embed(ids, sg, kb), power(sg, kb, m.K); acc = []
    for t in range(m.K): x = m.step(x); acc.append((m.logits(x, ids).argmax(-1) == y[t]).float().mean().item())
    print(f'n={n} accuracy after loop 1,2,4,8,16,32,64:', [round(acc[t - 1], 4) for t in (1, 2, 4, 8, 16, 32, 64)], 'largest |state|', round(x.abs().max().item(), 2))
print('nonzero', sum((w != 0).sum().item() for k, w in m.named_parameters() if k not in ('WP', 'WR')))
