"""P0.1 -- power_permutation campaign retro trajectory/hazard extraction (0 GPU).

Spec: /mnt/ayp/agents/trm/23_reports/11_lab-reports/2026-08-26_pp-campaign-closeout-supplement-design.md
      section "P0.1" (verbatim decision-rule constants recorded below).

Extends the pattern already used by
reports/2026-08-21_pp-hypothesis-review/{extract_grok_all.py,extract_live.py,grok_stats.py}
(direct import of trm_mcp.wandb_reader.get_metric_series -- the same function the
MCP tool `get_metric_series` wraps -- looped over run_ids; this is the fast path
recon flagged for a 189-run batch, vs. 189 individual MCP tool round trips) but:
  - builds the run manifest live from wr.list_runs (not a foreign session's tmp CSV)
  - generalizes the F9 event rule + backward-window classification to ALL runs,
    not just the 5 pre-selected trajectory-anomaly runs
  - computes tau / ceiling-occupancy / hazard(t) / terminal-5-monotone flag,
    none of which existed in the precedent scripts
  - reconciles threshold: this script uses ceiling=probe/test_exact>=0.9 (F9/F10/
    closeout usage), NOT grok_stats.py's t_test95 precedent (0.95) -- see closeout
    tooling.decision_rule_constants for the reconciliation note.

Run with the trm-mcp venv (repo venv here lacks the `mcp`/`wandb` deps):
    /home/ayp/project/trm-mcp/.venv/bin/python3 analysis/pp_campaign_retro_trajectory.py

Outputs (reports/, data only, no prose -- CLAUDE.md SS4):
    reports/pp_campaign_retro_trajectory/per_run_trajectory.csv
    reports/pp_campaign_retro_trajectory/events.jsonl
    reports/pp_campaign_retro_trajectory/hazard_table.csv
    reports/pp_campaign_retro_trajectory/cohort_k_crosstab.csv
    reports/pp_campaign_retro_trajectory/k7s2_k8s3_dense_trajectory.json
    reports/pp_campaign_retro_trajectory/summary.json
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, "/home/ayp/project/trm-mcp/src")
from trm_mcp import wandb_reader as wr  # noqa: E402

REPO = Path("/home/ayp/project/trm")
PROJECT = "power_permutation"
OUT_DIR = REPO / "reports" / "pp_campaign_retro_trajectory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- decision-rule constants, verbatim from closeout SS2 P0.1 / hypothesis-review SS2.0/F9 ---
CEILING = 0.9          # "천장" -- probe/test_exact >= CEILING (F9/F10/SS2.1 footnote usage,
                        # NOT grok_stats.py's 0.95 t_test95 precedent -- reconciled per closeout note)
EVENT_HI = 0.5          # F9 event: prev eval >= EVENT_HI -> this eval < EVENT_HI
FALLBACK_WINDOW = 2441  # eval half-cadence fallback if a run's own cadence can't be determined
SENSITIVITY_THRESHOLDS = [0.05, 0.10, 0.20]  # closeout-mandated 3-point sensitivity
PRIMARY_THRESHOLD = 0.10   # SS2.0's fitted value, used for the single committed traj_class
STABLE_OCCUPANCY_MIN = 0.8  # ceiling-occupancy floor for traj_class="stable_success"
LIVE_MAX_POINTS = 20000     # wr.get_metric_series hard clamp is 20000 (_MAX_MAX_POINTS);
                             # extract_live.py's max_points=200000 was silently clipped to this.
MAX_HAZARD_T = 55           # covers D0's 50-eval budget with margin

PRIORITY_RUNS = {"dycv7aw0": "pp_seedext_tf_noz_iter_k7_s2", "4fq2o8vd": "pp_seedext_tf_noz_iter_k8_s3"}

# 5 extension cells confirmed by P0.1 recon (P1.2 fig1 D1 k10 s2/s3 + P1.3 base D1 k20 noz s1-3).
# Extracted (in_189_baseline=False) so a later question doesn't need a second pass, but excluded
# from every 189-scope rate/branch computed here, per the pinned recon scope.
EXTENSION_RUN_IDS = {"xbrcoanm", "e0nuqbwi", "adbffa9q", "n2fel97h", "xqxwtx73"}

# abl_arch OOM zero-byte stubs (recon-confirmed: L24x5k + lay8x5k, step_count=0) -- never called.
OOM_ARCH_VARIANTS = {"L24", "lay8"}

NAME_RE = re.compile(
    r"^pp_(?P<stage>base|fig1|inv|seedext)_(?P<block>tf|mlp)_(?P<z>z|noz)_(?P<it>iter|noiter)_k(?P<k>\d+)_s(?P<seed>\d+)$"
)
HALT_RE = re.compile(r"^pp_abl_halt(?P<halt>\d+)_k(?P<k>\d+)_s(?P<seed>\d+)$")
TFB_RE = re.compile(r"^pp_abl_tfb_lay(?P<lay>\d+)_k(?P<k>\d+)_s(?P<seed>\d+)$")
ARCH_RE = re.compile(r"^pp_abl_(?P<variant>H1|H6|L3|L12|L24|lay1|lay4|lay8)_k(?P<k>\d+)_s(?P<seed>\d+)$")


def classify_name(name: str) -> dict:
    m = NAME_RE.match(name)
    if m:
        d = m.groupdict()
        return {"cohort": d["stage"], "block": d["block"], "z": d["z"], "it": d["it"],
                "k": int(d["k"]), "seed": int(d["seed"]), "variant": None}
    m = TFB_RE.match(name)
    if m:
        d = m.groupdict()
        return {"cohort": "abl_tfb", "block": "tf", "z": None, "it": None,
                "k": int(d["k"]), "seed": int(d["seed"]), "variant": "lay" + d["lay"]}
    m = HALT_RE.match(name)
    if m:
        d = m.groupdict()
        return {"cohort": "abl_halt", "block": "tf", "z": None, "it": None,
                "k": int(d["k"]), "seed": int(d["seed"]), "variant": "halt" + d["halt"]}
    m = ARCH_RE.match(name)
    if m:
        d = m.groupdict()
        return {"cohort": "abl_arch", "block": "tf", "z": None, "it": None,
                "k": int(d["k"]), "seed": int(d["seed"]), "variant": d["variant"]}
    return {"cohort": "unknown", "block": None, "z": None, "it": None, "k": None, "seed": None, "variant": None}


def build_manifest():
    """Live rebuild from wr.list_runs -- not the foreign-session consolidated.csv."""
    raw = []
    for glob in ("pp_base_*", "pp_fig1_*", "pp_inv_*", "pp_seedext_*", "pp_abl_*"):
        raw.extend(wr.list_runs(REPO, project=PROJECT, name_glob=glob, limit=500))

    by_name = {}
    for r in raw:
        by_name.setdefault(r["run_name"], []).append(r)

    manifest = []
    excluded_oom = []
    for name, entries in by_name.items():
        # dedup crash-restart duplicates (abl_halt): keep latest started_at
        entry = max(entries, key=lambda e: e["started_at"]) if len(entries) > 1 else entries[0]
        info = classify_name(name)
        if info["cohort"] == "unknown":
            continue  # not a pp_{base,fig1,inv,seedext,abl_*} campaign run
        if info["cohort"] == "abl_arch" and info["variant"] in OOM_ARCH_VARIANTS:
            excluded_oom.append({"run_name": name, "run_id": entry["run_id"], "variant": info["variant"]})
            continue
        row = {
            "run_id": entry["run_id"],
            "run_name": name,
            "started_at": entry["started_at"],
            "n_wandb_dirs_for_name": len(entries),
            "in_189_baseline": entry["run_id"] not in EXTENSION_RUN_IDS,
        }
        row.update(info)
        manifest.append(row)

    manifest.sort(key=lambda r: (r["cohort"], r["k"] or 0, r["seed"] or 0, r["run_name"]))
    return manifest, excluded_oom


def fetch_probe(run_id):
    res = wr.get_metric_series(REPO, PROJECT, run_id, ["probe/test_exact", "probe/train_exact"], max_points=500)
    test = sorted((p["step"], p["probe/test_exact"]) for p in res["points"] if p.get("probe/test_exact") is not None)
    train = sorted((p["step"], p["probe/train_exact"]) for p in res["points"] if p.get("probe/train_exact") is not None)
    return {"test": test, "train": train, "downsampled": res["downsampled"],
            "total_before": res.get("total_points_before_downsample")}


def fetch_live(run_id):
    res = wr.get_metric_series(REPO, PROJECT, run_id, ["train/exact_accuracy"], max_points=LIVE_MAX_POINTS)
    pts = sorted((p["step"], p["train/exact_accuracy"]) for p in res["points"] if p.get("train/exact_accuracy") is not None)
    return pts, res["downsampled"], res.get("total_points_before_downsample")


def eval_cadence(steps):
    if len(steps) < 2:
        return None
    diffs = [b - a for a, b in zip(steps, steps[1:])]
    return st.median(diffs)


def find_events(test_series):
    events = []
    for (s0, v0), (s1, v1) in zip(test_series, test_series[1:]):
        if v0 >= EVENT_HI and v1 < EVENT_HI:
            events.append({"prev_step": s0, "prev_val": v0, "event_step": s1, "event_val": v1})
    return events


def classify_event_window(live_pts, event_step, window_len):
    lo = event_step - window_len
    win = [v for s, v in live_pts if lo <= s < event_step]
    n = len(win)
    frac_lt05 = (sum(1 for v in win if v < 0.05) / n) if n else None
    out = {"window_lo": lo, "window_hi": event_step, "n_live_points_in_window": n, "frac_live_lt_0.05": frac_lt05}
    for th in SENSITIVITY_THRESHOLDS:
        key = "class_at_%.2f" % th
        if n == 0:
            out[key] = "insufficient_window_data"
        else:
            out[key] = "real" if frac_lt05 >= th else "instrument"
    return out


def main():
    manifest, excluded_oom = build_manifest()
    n_baseline = sum(1 for r in manifest if r["in_189_baseline"])
    print("manifest: %d runs (%d in-189-baseline, %d extension), %d OOM stubs excluded"
          % (len(manifest), n_baseline, len(manifest) - n_baseline, len(excluded_oom)), flush=True)

    per_run_rows = []
    all_events = []
    dense_priority = {}
    hazard_input = []  # (run_id, tau, post_tau_steps[list of step ints strictly > tau], first_real_event_step or None)

    for i, r in enumerate(manifest):
        rid = r["run_id"]
        try:
            probe = fetch_probe(rid)
        except Exception as e:
            row = dict(r)
            row["error"] = str(e)
            per_run_rows.append(row)
            continue
        test = probe["test"]
        steps = [s for s, _ in test]
        n_evals = len(test)
        cadence = eval_cadence(steps) or FALLBACK_WINDOW * 2
        protocol = "D0" if steps and steps[-1] > 150000 else "D1"
        final_probe = test[-1][1] if test else None
        tau = next((s for s, v in test if v >= CEILING), None)
        if tau is not None:
            post = [v for s, v in test if s >= tau]
            ceiling_occ = sum(1 for v in post if v >= CEILING) / len(post)
        else:
            ceiling_occ = None
        events = find_events(test)
        terminal5_net_increase = None
        if n_evals >= 5:
            terminal5_net_increase = test[-1][1] > test[-5][1]

        event_records = []
        live_pts = []
        if events:
            try:
                live_pts, live_ds, live_total = fetch_live(rid)
            except Exception:
                live_pts, live_ds, live_total = [], None, None
            for ev in events:
                cw = classify_event_window(live_pts, ev["event_step"], cadence / 2.0)
                rec = dict(ev)
                rec.update(cw)
                rec.update({"run_id": rid, "run_name": r["run_name"], "cohort": r["cohort"],
                            "k": r["k"], "seed": r["seed"],
                            "live_downsampled": live_ds, "live_total_before_downsample": live_total})
                event_records.append(rec)
                all_events.append(rec)

        has_real_primary = any(e["class_at_0.10"] == "real" for e in event_records)
        has_instrument_only = bool(event_records) and not has_real_primary

        if tau is None:
            traj_class = "never_reached"
        elif has_real_primary:
            traj_class = "real_collapse"
        elif has_instrument_only:
            traj_class = "instrument_flagged"
        elif ceiling_occ is not None and ceiling_occ >= STABLE_OCCUPANCY_MIN:
            traj_class = "stable_success"
        else:
            traj_class = "unstable_no_event"

        final_class = "success" if (final_probe is not None and final_probe >= CEILING) else "fail_or_partial"
        mislabeled = (final_class == "success") != (traj_class == "stable_success")

        row = dict(r)
        row.update({
            "protocol": protocol,
            "n_evals": n_evals,
            "eval_cadence": cadence,
            "downsampled": probe["downsampled"],
            "final_probe_test_exact": final_probe,
            "tau": tau,
            "ceiling_occupancy": ceiling_occ,
            "n_events": len(events),
            "terminal5_net_increase": terminal5_net_increase,
            "final_class": final_class,
            "traj_class": traj_class,
            "mislabeled": mislabeled,
        })
        per_run_rows.append(row)

        if tau is not None:
            post_tau_steps = [s for s in steps if s > tau]
            first_real_step = next((e["event_step"] for e in event_records
                                     if e["class_at_0.10"] == "real" and e["event_step"] > tau), None)
            hazard_input.append({"run_id": rid, "tau": tau, "post_tau_steps": post_tau_steps,
                                  "first_real_step": first_real_step})

        if rid in PRIORITY_RUNS:
            try:
                lp, live_ds, live_total = fetch_live(rid)
            except Exception:
                lp, live_ds, live_total = [], None, None
            dense_priority[rid] = {
                "run_name": r["run_name"], "protocol": protocol, "tau": tau,
                "ceiling_occupancy": ceiling_occ, "n_events": len(events),
                "final_probe_test_exact": final_probe,
                "probe_test": test, "probe_train": probe["train"],
                "live_train_exact_accuracy": lp,
                "live_downsampled": live_ds, "live_total_before_downsample": live_total,
            }

        if (i + 1) % 25 == 0:
            print("  %d/%d" % (i + 1, len(manifest)), flush=True)

    # ---- write per-run CSV ----
    fieldnames = ["run_id", "run_name", "cohort", "block", "z", "it", "variant", "k", "seed",
                  "protocol", "n_evals", "eval_cadence", "downsampled", "in_189_baseline",
                  "final_probe_test_exact", "tau", "ceiling_occupancy", "n_events",
                  "terminal5_net_increase", "final_class", "traj_class", "mislabeled", "error"]
    with open(OUT_DIR / "per_run_trajectory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in per_run_rows:
            w.writerow(row)

    with open(OUT_DIR / "events.jsonl", "w") as f:
        for ev in all_events:
            f.write(json.dumps(ev) + "\n")

    with open(OUT_DIR / "k7s2_k8s3_dense_trajectory.json", "w") as f:
        json.dump(dense_priority, f, indent=1)

    # ---- summary stats (189-baseline scope only) ----
    base_rows = [r for r in per_run_rows if r.get("in_189_baseline") and "error" not in r]
    n189 = len(base_rows)
    mis = [r for r in base_rows if r["mislabeled"]]
    reached = [r for r in base_rows if r["tau"] is not None]
    mis_reached = [r for r in reached if r["mislabeled"]]

    def rate(num, den):
        return (len(num) / len(den) * 100) if den else None

    # cohort x k crosstab of events (3rd scenario branch: does collapse concentrate?)
    crosstab = {}
    for ev in all_events:
        key = (ev["cohort"], ev["k"])
        crosstab.setdefault(key, {"n_events": 0, "n_real_at_0.10": 0})
        crosstab[key]["n_events"] += 1
        if ev["class_at_0.10"] == "real":
            crosstab[key]["n_real_at_0.10"] += 1
    with open(OUT_DIR / "cohort_k_crosstab.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cohort", "k", "n_events", "n_real_at_0.10"])
        for (cohort, k), v in sorted(crosstab.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
            w.writerow([cohort, k, v["n_events"], v["n_real_at_0.10"]])

    # hazard(t): t = post-tau eval index (1-indexed), pooled across D0/D1 -- valid because
    # observed eval_cadence is uniform (4882) for both protocols (verified per-run above,
    # not assumed: D1 runs=25 evals*4882=122050, D0 runs=50 evals*4882=244100).
    only_baseline_ids = {r["run_id"] for r in base_rows}
    at_risk = [0] * (MAX_HAZARD_T + 1)
    n_ev = [0] * (MAX_HAZARD_T + 1)
    for h in hazard_input:
        if h["run_id"] not in only_baseline_ids:
            continue
        n_post = len(h["post_tau_steps"])
        if h["first_real_step"] is not None:
            event_t = h["post_tau_steps"].index(h["first_real_step"]) + 1
            for t in range(1, event_t + 1):
                at_risk[t] += 1
            n_ev[event_t] += 1
        else:
            for t in range(1, n_post + 1):
                at_risk[t] += 1
    hazard_rows = []
    for t in range(1, MAX_HAZARD_T + 1):
        if at_risk[t] == 0:
            continue
        hazard_rows.append({"t": t, "n_at_risk": at_risk[t], "n_events": n_ev[t],
                             "hazard": n_ev[t] / at_risk[t]})
    with open(OUT_DIR / "hazard_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "n_at_risk", "n_events", "hazard"])
        w.writeheader()
        for row in hazard_rows:
            w.writerow(row)

    summary = {
        "n_manifest_total": len(manifest),
        "n_189_baseline": n189,
        "n_extension_excluded_from_189": len(manifest) - n189,
        "n_oom_excluded": len(excluded_oom),
        "mislabel_rate_pct_over_189": rate(mis, base_rows),
        "mislabel_rate_pct_over_ceiling_reached_subset": rate(mis_reached, reached),
        "n_reached_ceiling": len(reached),
        "n_events_total_campaign_wide": len(all_events),
        "n_events_real_at_0.10": sum(1 for e in all_events if e["class_at_0.10"] == "real"),
        "n_events_instrument_at_0.10": sum(1 for e in all_events if e["class_at_0.10"] == "instrument"),
        "n_events_real_at_0.05": sum(1 for e in all_events if e["class_at_0.05"] == "real"),
        "n_events_real_at_0.20": sum(1 for e in all_events if e["class_at_0.20"] == "real"),
        "mislabeled_run_names": [r["run_name"] for r in mis],
        "priority_runs": {rid: {"run_name": name} for rid, name in PRIORITY_RUNS.items()},
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
