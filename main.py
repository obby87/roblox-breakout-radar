#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON and writes {"ranked": [...]} -- the eligible games
(visits < 25,000) most likely to pass 100,000 visits within 30 days,
likeliest first, at most 10.

Approach (see README.md for the summary):
  1. Estimate the week kind (nothing / quiet / normal / viral) from
     platform-wide drift over ALL games in the snapshot.
  2. Score each eligible game with a gradient-boosted tree model
     (40 trees, depth 4) on 18 features: growth slopes, robust recent
     level, favorites share, session length, spike-robustness and
     interactions. The fitted weights live in model.json next to this file.
  3. Take the top-k by predicted probability, k by estimated kind:
     nothing -> 0, quiet -> 2, normal -> 5, viral -> 10.

Usage / invocation (the grader mounts the case at /input/<id>.in and
expects /output/<id>.out):
  main.py [<input> [<output>]]
    <input>  a path ending in .in (id = basename minus .in),
             a bare case id (read /input/<id>.in),
             or omitted (scan /input/ for the single *.in file).
    <output> explicit output path (for local testing); otherwise
             /output/<id>.out (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
             override the directories when set).
On any unexpected error the program still writes {"ranked": []} -- a
valid empty answer beats a crash. Stdlib only, deterministic, no
randomness, no time dependence.
"""
import json
import math
import os
import statistics
import sys

FEATURE_NAMES = [
    "cov", "g", "g_rec", "fav", "sess", "spike", "nz", "logL",
    "up_frac", "last_ratio", "logdays", "kind", "visits",
    "gfav", "gsess", "req_cov", "log_proj", "log_req",
]
KIND_CODE = {"nothing": 0.0, "quiet": 1.0, "normal": 2.0, "viral": 3.0}
PICKS_BY_KIND = {"nothing": 0, "quiet": 2, "normal": 5, "viral": 10}
ELIGIBLE_BELOW = 25000
TARGET_VISITS = 100000


def ols_log_slope(pairs):
    """OLS slope of log(v+1) against day index over (index, value) pairs."""
    if len(pairs) < 2:
        return 0.0
    n = len(pairs)
    mx = sum(p[0] for p in pairs) / n
    my = sum(math.log(p[1] + 1) for p in pairs) / n
    denom = sum((p[0] - mx) ** 2 for p in pairs)
    if denom == 0:
        return 0.0
    return sum((p[0] - mx) * (math.log(p[1] + 1) - my)
               for p in pairs) / denom


def platform_drift(games):
    """Median drift indicators over ALL games (eligible or not).

    ratio: mean(last 3 days) / mean(first 3 days), skipping games whose
    first-3 mean is 0. slope: per-game log-slope over all daily counts,
    skipping games whose overall mean is 0.
    """
    ratios, slopes = [], []
    for game in games:
        d = game.get("daily_visits") or []
        if not d:
            continue
        first = sum(d[:3]) / 3.0
        last = sum(d[-3:]) / 3.0
        if first > 0:
            ratios.append(last / first)
        if sum(d) / len(d) > 0:
            slopes.append(ols_log_slope(list(enumerate(d))))
    med_ratio = statistics.median(ratios) if ratios else 1.0
    med_slope = statistics.median(slopes) if slopes else 0.0
    return med_ratio, med_slope


def classify_week(med_ratio, med_slope):
    """Week kind from platform drift; thresholds sit mid-gap between the
    kinds seen in the practice snapshots."""
    if med_ratio < 0.85 or med_slope < -0.0085:
        return "nothing"
    if med_ratio > 1.25 or med_slope > 0.015:
        return "viral"
    if med_ratio > 1.06 or med_slope > 0.004:
        return "normal"
    return "quiet"


def extract_features(game, kind):
    """The 18 model features, in FEATURE_NAMES order."""
    d = list(game.get("daily_visits") or [])
    n = len(d)
    nz_pairs = [(i, v) for i, v in enumerate(d) if v > 0]
    nz = len(nz_pairs)
    nz_values = [v for _, v in nz_pairs]
    # Robust recent level: median of the last 5 nonzero days. A one-day
    # spike cannot inflate it; nonzero-only so a new launch keeps its
    # launch level instead of 0.
    tail = nz_values[-5:] if nz >= 1 else [0]
    level = statistics.median(tail)
    # Growth over nonzero days only -- zeros would fake a huge slope.
    slope = ols_log_slope(nz_pairs) if nz >= 4 else 0.0
    slope = max(-0.10, min(0.30, slope))
    # Recent slope over the last 7 days: catches launch-then-fade
    # plateaus (high level, declining) the full-window slope misses.
    recent_pairs = [(i, v) for i, v in nz_pairs if i >= n - 7]
    slope_rec = ols_log_slope(recent_pairs) if nz >= 3 else 0.0
    slope_rec = max(-0.30, min(0.30, slope_rec))

    visits = game.get("visits") or 0
    fav = min((game.get("favorites") or 0) / visits, 0.15) if visits else 0.0
    sess = min(game.get("avg_session_min") or 0.0, 40.0)
    mean_last3 = sum(d[-3:]) / 3.0
    spike = min(max(math.log(max(mean_last3, 1) / max(level, 1)), 0.0), 2.0)
    last7 = nz_values[-7:]
    ups = sum(1 for a, b in zip(last7, last7[1:]) if b > a)
    up_frac = ups / max(1, len(last7) - 1)
    last_ratio = min(d[-1] / level, 5.0) if level > 0 else 0.0
    req = (TARGET_VISITS - visits) / 30.0
    g_pos = max(slope, 0.0)
    # Damped exponential projection of 30-day gains (growth decays).
    gd = min(g_pos, 0.20) * 0.55
    proj = level * ((1 + gd) ** 30 - 1) / gd if gd > 1e-6 else level * 30

    vals = {
        "cov": math.log(max(visits + 30 * level, 1) / float(TARGET_VISITS)),
        "g": slope,
        "g_rec": slope_rec,
        "fav": fav,
        "sess": sess,
        "spike": spike,
        "nz": float(nz),
        "logL": math.log10(level + 1.0),
        "up_frac": up_frac,
        "last_ratio": last_ratio,
        "logdays": math.log10((game.get("days_since_release") or 0) + 1.0),
        "kind": KIND_CODE[kind],
        "visits": math.log10(visits + 1.0),
        "gfav": g_pos * fav * 100.0,
        "gsess": g_pos * sess,
        "req_cov": 30 * level / req if req > 0 else 0.0,
        "log_proj": math.log10(max(proj, 1.0)),
        "log_req": math.log10(max(req, 1.0)),
    }
    return [vals[name] for name in FEATURE_NAMES]


def tree_apply(node, x):
    """Walk one fitted tree: [feat, thr, left, right] or ["v", value]."""
    while node[0] != "v":
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node[1]


def model_probability(model, x):
    """P(breakout) = sigmoid(base + lr * sum of tree outputs)."""
    total = model["base_logodds"]
    lr = model["lr"]
    for tree in model["trees"]:
        total += lr * tree_apply(tree, x)
    if total > 30:
        return 1.0
    if total < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-total))


def rank_snapshot(snap, model):
    """Return the ranked pick list for one snapshot dict."""
    games = snap.get("games") or []
    kind = classify_week(*platform_drift(games))
    scored = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE_BELOW:
            continue
        x = extract_features(game, kind)
        scored.append((model_probability(model, x), game["id"]))
    # Stable sort: ties keep input order.
    scored.sort(key=lambda t: -t[0])
    k = PICKS_BY_KIND[kind]
    return [gid for _, gid in scored[:k]]


def resolve_paths(argv):
    """Work out (input_path, case_id, output_path) from argv / env.

    Rules, in order: argv[1] a path ending in .in; argv[1] a bare id;
    no argv -> scan /input/ for the single *.in file. Env vars
    MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories.
    argv[2] is an explicit output path (local testing).
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    in_path = None
    case_id = None
    if len(argv) > 1:
        arg = argv[1]
        if arg.endswith(".in"):
            in_path = arg
            case_id = os.path.basename(arg)[:-3]
        elif os.path.isfile(arg):
            in_path = arg
            case_id = os.path.splitext(os.path.basename(arg))[0]
        else:
            case_id = arg
            in_path = os.path.join(in_dir, case_id + ".in")
    else:
        try:
            cands = sorted(f for f in os.listdir(in_dir)
                           if f.endswith(".in"))
        except OSError:
            cands = []
        if cands:
            case_id = cands[0][:-3]
            in_path = os.path.join(in_dir, cands[0])
    if len(argv) > 2:
        out_path = argv[2]
    elif case_id is not None:
        out_path = os.path.join(out_dir, case_id + ".out")
    else:
        out_path = None
    return in_path, case_id, out_path


def write_answer(out_path, ranked):
    if out_path is None:
        return
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"ranked": ranked}, fh)


def main(argv):
    in_path, _case_id, out_path = resolve_paths(argv)
    try:
        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "model.json")
        with open(model_path) as fh:
            model = json.load(fh)
        with open(in_path) as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap, model)
    except Exception:
        # Any unexpected input still gets a valid (empty) answer.
        ranked = []
    try:
        write_answer(out_path, ranked)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
