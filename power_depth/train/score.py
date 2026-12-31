"""load(path) -> f(sigma: LongTensor[B, n]) -> predictions LongTensor[B, n], for a directory under candidates/.

sigma[b, i] is the image of item i; the prediction at [b, i] is the network's guess for sigma^k(i).
tie_tol: 0 gives plain argmax. The theorem asks for a strictly largest logit; past the limit these networks give exactly
equal logits to all unreachable items (spread about 1e-6 in float32, 1e-15 in float64), so plain argmax then picks one by
rounding noise. With tie_tol = 1e-3 such a tie returns -1, i.e. counts as a failure.
config.json next to state.pt holds k and the architecture.
"""
import json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load(path, tie_tol=0.0):
    cfg = json.load(open(os.path.join(path, "config.json")))
    state = torch.load(os.path.join(path, "state.pt"), weights_only=True)
    if cfg["arm"] == "A":
        from softnet import SoftNet
        net = SoftNet(**cfg["net"], gen=torch.Generator().manual_seed(0))
    elif cfg["arm"] == "B":
        from train_b import Model_ACTV2, forward
        model = Model_ACTV2(cfg["net"])
        net = model
    else:
        raise ValueError(cfg["arm"])
    net.load_state_dict(state, strict=True)
    net.eval()
    logits = net if cfg["arm"] == "A" else (lambda s: forward(net, s))

    @torch.no_grad()
    def f(sigma):
        assert sigma.dtype == torch.long and sigma.ndim == 2
        assert (sigma.sort(-1).values == torch.arange(sigma.shape[1])).all(), "rows must be permutations"
        out = []
        for s in sigma.split(16):
            top, idx = logits(s).topk(2, -1)
            out.append(torch.where(top[..., 0] - top[..., 1] >= tie_tol, idx[..., 0], -1))
        return torch.cat(out)

    f.net, f.config = net, cfg
    return f
