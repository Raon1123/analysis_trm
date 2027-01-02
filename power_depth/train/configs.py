"""Every training setting, by name. `candidate` = runs whose networks go to the sealed test.

A config fixes the recipe and budget for one depth; the 'yes' cell k and the 'no' cell k + 1 use the same config.
n_lo >= 2k for the larger k of the pair.
"""
_BASE = dict(arm="symA", c=16, h=4, m=64, pos_keys=False, init_std=1.0, batch=16, lr=3e-3, steps=4000, decay_from=0.5,
             aux_weight=0.0, aux_until=0.6, log_every=500, eval_ns=[12, 16, 24, 32, 64, 128], candidate=False)
_L1 = dict(n_lo=8, n_hi=16, eval_ns=[8, 16, 32, 64, 128, 256], candidate=True)
_L2 = dict(n_lo=12, n_hi=20, eval_ns=[12, 20, 32, 64, 128, 256], candidate=True)
_L3 = dict(n_lo=30, n_hi=34, batch=4, eval_ns=[30, 34, 48, 64, 128, 256], candidate=True)
_POS = dict(arm="posA", pos_keys=True)
CONFIGS = {
    "explore": {**_BASE, "n_lo": 8, "n_hi": 16},
    "L1": {**_BASE, **_L1}, "L2": {**_BASE, **_L2}, "L3": {**_BASE, **_L3},
    # keys made from the position embedding only: predicted limit 2^L
    "posL1": {**_BASE, **_L1, **_POS}, "posL2": {**_BASE, **_L2, **_POS}, "posL3": {**_BASE, **_L3, **_POS},
}

# Round 2: twice the steps, and a fifth of the batches from larger n. Chosen on development seeds >= 100 only.
_R2 = dict(steps=8000, n_wide=48, p_wide=0.2, candidate=False)
for _name in ("L1", "L2", "L3", "posL1", "posL2", "posL3"):
    CONFIGS["dev_" + _name] = {**CONFIGS[_name], **_R2}

# Second search (development seeds >= 100): larger Adam eps and beta2 against loss spikes after convergence, larger
# batches, larger n only in the last part of training, when the step size is already falling.
_S = dict(steps=6000, batch=8, lr=2e-3, beta2=0.999, eps=1e-5, n_wide=48, p_wide=0.2, wide_from=0.7, candidate=False)
CONFIGS["s1_L3"] = {**CONFIGS["L3"], **_S}
CONFIGS["s2_L3"] = {**CONFIGS["L3"], **_S, "c": 24, "h": 8, "m": 128}

# Third search. Errors of s2_L3 sit on cycles of length 10-19 and on n = 128, so: fewer n-cycles, larger n up to 96.
_S3 = dict(steps=6000, batch=8, lr=3e-3, beta2=0.999, eps=1e-6, c=32, h=8, m=128, cyc_frac=0.25,
           n_wide=96, p_wide=0.15, wide_from=0.4, wide_log=True, candidate=False)
_AUX = dict(aux_weight=0.3, aux_until=0.4, aux_skip_last=1)  # layers before the last must have their window readable
CONFIGS["s3_L3"] = {**CONFIGS["L3"], **_S3}
CONFIGS["s4_L3"] = {**CONFIGS["L3"], **_S3, **_AUX}

# Fourth search: how reliably does stage 1 converge? h1 = round 1 network, h2 = wider, h3 = h1 + hint (layers before the
# last must have the two ends of their window readable, weight fading to 0).
_H = dict(steps=12000, steps2=2500, log_every=250, stage1_only=True, candidate=False, eval_ns=[32])
CONFIGS["h1_L3"] = {**CONFIGS["L3"], **_H}
CONFIGS["h2_L3"] = {**CONFIGS["L3"], **_H, "c": 24, "h": 8, "m": 128}
CONFIGS["h3_L3"] = {**CONFIGS["L3"], **_H, "aux_weight": 0.3, "aux_until": 0.5, "aux_skip_last": 1, "aux_ends": True}

# Result: h1 3 of 3 and h2 3 of 3 converge (4500-9500 steps), h3 0 of 3. Round 2 recipe = round 1 network, final answer
# only, two stages. "good" = that many validations in a row (every log_every steps) with every answer right.
_R2 = dict(steps=16000, steps2=3000, log_every=250, good=4, lr2=0.3, eps2=1e-5, n_wide=96, p_wide=0.3, wide_log=True,
           candidate=False)
for _name in ("L1", "L2", "L3", "posL1", "posL2", "posL3"):
    CONFIGS["t_" + _name] = {**CONFIGS[_name], **_R2}

_B = dict(arm="repoB", n=24, hidden=128, heads=8, expansion=2.0, batch=128, lr=1e-3, wd=0.0, steps=10000, decay_from=0.5,
          log_every=250, candidate=False)
CONFIGS_B = {"Bexplore1": {**_B, "L": 1}, "Bexplore2": {**_B, "L": 2}}
CONFIGS_B |= {
    "B1": {**_B, "L": 1, "steps": 3000},  # k = 2 against k = 3, same budget
    "B1long": {**_B, "L": 1, "steps": 10000},
    "B1n48": {**_B, "L": 1, "steps": 3000, "n": 48},  # same width, twice the items
    "B2": {**_B, "L": 2, "steps": 10000},  # k = 5 against k = 6; identical to Bexplore2
}
CONFIGS_B["B1n32h256"] = {**_B, "L": 1, "steps": 3000, "n": 32, "hidden": 256}
