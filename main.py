"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<id>.in and writes {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR/<id>.out.

Method (all statistics robust, in log10 amplitude space):
  1. Split off low "floor" readings (inactive periods) with a largest-gap
     split of the sorted log values below the median.
  2. Apply insufficient-data rules A (active count < 15) and B
     (active span < 14 days).
  3. Remove isolated glitches (Hampel-style) for estimation only.
  4. Bin the active readings by count (~18 bins) and fit four models on
     the bin medians: flat, step, rise (flat then linear), spike
     (elevated run returning to baseline).  Pick the best by robust
     residual, requiring a minimum persistent shift.
  5. Apply insufficient-data rule C (short elevated tail at the very
     end) and the confirmed-change evidence requirements.
  6. Refine onset on the raw readings around the winning change point.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- tunables -------------------------------------------------------------
FLOOR_GAP = 0.15        # log10 gap needed to call the low group a floor
FLOOR_RATIO = 0.25      # low-group median must be below this x high median
GLITCH_DEV = 0.60       # log10 deviation from local median to call a glitch
SHIFT_MIN = 0.06        # log10, minimum persistent level shift (~15%)
SHIFT_SIGMA = 3.0       # shift must exceed this x within-segment spread
TARGET_BINS = 30
MIN_PRE_READINGS = 6
MIN_PRE_SPAN = 10.0
MIN_POST_READINGS = 7
MIN_POST_SPAN = 14.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad(xs, c=0.0):
    if not xs:
        return 0.0
    m = median(xs)
    return median([abs(x - m) for x in xs])


def logv(v):
    # values are positive amplitudes; a literal 0 is a floor reading
    return math.log10(v) if v > 0 else -9.0


# --- step 1: floor / inactive readings ------------------------------------
def split_floor(z):
    """Return a boolean mask: True where the reading is a floor reading."""
    n = len(z)
    if n < 8:
        return [False] * n
    s = sorted(z)
    med = median(z)
    # largest gap between consecutive sorted log values anywhere in
    # the range (the floor gap is the widest split; a step's gap is
    # guarded by the ratio / absolute checks below, not by position)
    best_gap = 0.0
    best_i = -1
    for i in range(n - 1):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_i < 0 or best_gap <= FLOOR_GAP:
        return [False] * n
    lo = s[:best_i + 1]
    hi = s[best_i + 1:]
    if len(lo) == 1 and best_gap <= 0.5:
        # a lone low reading is a glitch, not an inactive period
        return [False] * n
    if median(lo) > median(hi) + math.log10(1.0 / FLOOR_RATIO):
        # low group not low enough relative to the rest
        return [False] * n
    # A genuine step's pre-level must not be mistaken for a floor:
    # floor readings sit near zero in absolute terms (or are an
    # order of magnitude below the active level).
    lo_med = 10 ** median(lo)
    hi_med = 10 ** median(hi)
    if lo_med > 0.25 and lo_med >= 0.1 * hi_med:
        return [False] * n
    cut = s[best_i]
    return [zi <= cut for zi in z]


# --- step 1b: floor runs at low absolute levels -------------------------
def floor_runs(t, v, floor):
    """Second floor pass: a contiguous run of >=4 readings at very low
    absolute values (<= 0.2) is an inactive period even when the active
    baseline is so low (~0.3) that the value-gap split cannot see it.
    A run only counts as floor when the readings outside it sit at
    least twice as high, so a genuinely low flat baseline is untouched.
    """
    n = len(t)
    if n < 8:
        return floor
    out = list(floor)
    cap = math.log10(0.2)
    z = [logv(x) for x in v]
    # maximal runs of readings at or below the cap
    runs = []
    i = 0
    while i < n:
        if z[i] <= cap:
            j = i
            while j + 1 < n and z[j + 1] <= cap:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    if not runs:
        return out
    for (a, b) in runs:
        if b - a + 1 < 4:
            continue
        if any(out[k] for k in range(a, b + 1)):
            continue  # already handled by the gap split
        run_med = median([v[k] for k in range(a, b + 1)])
        outside = [v[k] for k in range(n)
                   if not any(aa <= k <= bb for aa, bb in runs)
                   and not out[k]]
        if len(outside) < 4:
            continue
        if median(outside) >= 2.0 * run_med:
            for k in range(a, b + 1):
                out[k] = True
    return out


# --- step 3: isolated glitches --------------------------------------------
def glitch_mask(t, z):
    """Flag isolated single readings far from their local median."""
    n = len(z)
    flags = [False] * n
    if n < 5:
        return flags
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        win = z[lo:i] + z[i + 1:hi]
        if len(win) < 3:
            continue
        m = median(win)
        spread = max(win) - min(win)
        if abs(z[i] - m) > GLITCH_DEV and spread < 0.5:
            flags[i] = True
    return flags


# --- step 4: binning --------------------------------------------------------
def make_bins(t, z, target=TARGET_BINS):
    """Bin consecutive readings; return list of (t_med, z_med, count, i0, i1)."""
    n = len(t)
    if n == 0:
        return []
    bsize = max(3, n // target)
    bins = []
    i = 0
    while i < n:
        j = min(n, i + bsize)
        bins.append((median(t[i:j]), median(z[i:j]), j - i, i, j))
        i = j
    return bins


def wmean_abs_resid(bins, levels):
    """Weighted mean absolute residual of bin medians vs per-bin levels."""
    tot = 0.0
    wsum = 0
    for b, lv in zip(bins, levels):
        tot += b[2] * abs(b[1] - lv)
        wsum += b[2]
    return tot / wsum if wsum else 0.0


def fit_models(bins):
    """Fit flat / step / rise / spike on bin medians.

    Returns dict with the best model per kind:
      {kind: (cost, params)} where cost is weighted mean abs residual.
    """
    nb = len(bins)
    lv = [b[1] for b in bins]
    wt = [b[2] for b in bins]
    flat = median(lv)
    base_cost = wmean_abs_resid(bins, [flat] * nb)
    out = {"flat": (base_cost, {"level": flat})}
    if nb < 5:
        return out

    def seg_level(a, b):
        # weighted median of bin levels in [a, b)
        vals = []
        for k in range(a, b):
            vals.extend([lv[k]] * wt[k])
        return median(vals) if vals else flat

    # --- step: one jump -----------------------------------------------
    best = None
    for s in range(2, nb - 1):
        l0 = seg_level(0, s)
        l1 = seg_level(s, nb)
        if abs(l1 - l0) < SHIFT_MIN:
            continue
        levels = [l0] * s + [l1] * (nb - s)
        c = wmean_abs_resid(bins, levels)
        if best is None or c < best[0]:
            best = (c, {"split": s, "pre": l0, "post": l1})
    if best is not None:
        out["step"] = best

    # --- rise: flat/slow drift, then a rising line ---------------------
    # The kink is chosen by two-line least squares: the pre segment may
    # drift slowly (two operating levels), the post segment rises.  SSE
    # picks the kink; the recorded cost stays the robust mean abs
    # residual so models compare on the same scale.
    best = None
    best_sse = None

    def wls(a, b):
        xs = [bins[j][0] for j in range(a, b)]
        ys = [lv[j] for j in range(a, b)]
        ws = [wt[j] for j in range(a, b)]
        sw = sum(ws)
        mx = sum(w * x for w, x in zip(ws, xs)) / sw
        my = sum(w * y for w, y in zip(ws, ys)) / sw
        sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
        if sxx <= 0:
            return my, 0.0
        sxy = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys))
        sl = sxy / sxx
        return my - sl * mx, sl

    for k in range(2, nb - 1):
        i1, s1 = wls(0, k)
        i2, s2 = wls(k, nb)
        tk = bins[k][0]
        rise_total = s2 * (bins[-1][0] - tk)
        if s2 <= 0 or rise_total < 0.15:
            continue
        sse = 0.0
        levels = []
        for j in range(nb):
            pred = (i1 + s1 * bins[j][0]) if j < k else (i2 + s2 * bins[j][0])
            levels.append(pred)
            sse += wt[j] * (lv[j] - pred) ** 2
        if best_sse is None or sse < best_sse:
            best_sse = sse
            c = wmean_abs_resid(bins, levels)
            best = (c, {"kink": k, "pre": i1 + s1 * tk, "slope": s2,
                        "kink_t": tk, "rise_total": rise_total,
                        "post_icept": i2, "post_slope": s2})
    if best is not None:
        out["rise"] = best

    # --- spike: elevated run returning to baseline ---------------------
    best = None
    for a in range(1, nb - 2):
        for b in range(a + 1, min(nb - 1, a + 5) + 1):
            pre = seg_level(0, a)
            mid = seg_level(a, b)
            post = seg_level(b, nb)
            if mid - pre < SHIFT_MIN:
                continue
            if mid - post < SHIFT_MIN:
                continue
            if abs(post - pre) > 0.10:
                continue
            levels = [pre] * a + [mid] * (b - a) + [post] * (nb - b)
            c = wmean_abs_resid(bins, levels)
            if best is None or c < best[0]:
                best = (c, {"start": a, "end": b, "pre": pre,
                            "mid": mid, "post": post})
    if best is not None:
        out["spike"] = best
    return out


def spread_of(bins, a, b):
    """Robust spread (MAD) of bin levels in [a, b)."""
    vals = [bins[k][1] for k in range(a, b)]
    if len(vals) < 2:
        return 0.0
    return mad(vals)


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    z = [logv(x) for x in v]

    # 1. floor readings (value-gap split, then low-absolute runs)
    floor = split_floor(z)
    floor = floor_runs(t, v, floor)
    at = [t[i] for i in range(n) if not floor[i]]
    az = [z[i] for i in range(n) if not floor[i]]
    na = len(at)

    # 2. rules A and B (glitches count as active readings here)
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # 3. glitches (estimation only)
    gl = glitch_mask(at, az)
    et = [at[i] for i in range(na) if not gl[i]]
    ez = [az[i] for i in range(na) if not gl[i]]
    if len(et) < 15:
        et, ez = at, az

    # Coarse bins for flat/step/rise (robust to operating levels),
    # fine bins for spike (short elevations need the resolution).
    bins = make_bins(et, ez, target=18)
    models = fit_models(bins)
    base_cost = models["flat"][0]
    nb = len(bins)
    bins_f = make_bins(et, ez, target=30)
    models_f = fit_models(bins_f)
    base_cost_f = models_f["flat"][0]

    # candidate change models, best-first by relative cost
    # (cost as a fraction of the flat cost on the same binning)
    cands = []
    for kind in ("step", "rise"):
        if kind in models:
            cands.append((models[kind][0] / base_cost, kind,
                          models[kind][1], bins))
    if "spike" in models_f:
        cands.append((models_f["spike"][0] / base_cost_f, "spike",
                      models_f["spike"][1], bins_f))
    cands.sort(key=lambda c: c[0])

    chosen = None
    chosen_bins = bins
    for rel, kind, p, kbins in cands:
        # must improve clearly over flat (relative cost on its binning)
        if rel > 0.80:
            continue
        nbk = len(kbins)
        if kind == "step":
            s = p["split"]
            shift = abs(p["post"] - p["pre"])
            sp = max(spread_of(kbins, 0, s), spread_of(kbins, s, nbk), 0.01)
            if shift < SHIFT_MIN or shift < SHIFT_SIGMA * sp:
                continue
            # the new level must persist to the end (else it is a spike)
            end_level = median([kbins[j][1]
                                for j in range(max(s, nbk - 3), nbk)])
            if abs(end_level - p["post"]) > 0.12:
                continue
            chosen = (kind, p)
            chosen_bins = kbins
            break
        if kind == "rise":
            k = p["kink"]
            sp = max(spread_of(kbins, 0, k), 0.01)
            if p["rise_total"] < SHIFT_MIN:
                continue
            # the end must still be elevated (else it is a spike)
            end_level = median([kbins[j][1]
                                for j in range(max(k, nbk - 3), nbk)])
            if end_level < p["pre"] + 0.5 * p["rise_total"]:
                continue
            # post-kink bins should mostly sit above the pre level
            above = sum(1 for j in range(k, nbk)
                        if kbins[j][1] > p["pre"] + 0.5 * SHIFT_MIN)
            if above < 0.6 * (nbk - k):
                continue
            chosen = (kind, p)
            chosen_bins = kbins
            break
        if kind == "spike":
            a, b = p["start"], p["end"]
            sp = max(spread_of(kbins, 0, a), spread_of(kbins, b, nbk), 0.01)
            if p["mid"] - p["pre"] < SHIFT_MIN:
                continue
            if p["mid"] - p["pre"] < SHIFT_SIGMA * sp:
                continue
            chosen = (kind, p)
            chosen_bins = kbins
            break

    # 5. rule C / confirmed-change evidence, then onset refinement
    if chosen is None:
        # rule C: clear upward departure only at the very end?
        res = rule_c(et, ez)
        if res is not None:
            return "insufficient_data", None
        return "no_change", None

    kind, p = chosen
    onset = refine_onset(kind, p, chosen_bins, et, ez)
    if onset is None:
        return "no_change", None

    # confirmed-change evidence requirements (on active readings)
    pre_idx = [i for i in range(len(at)) if at[i] < onset]
    post_idx = [i for i in range(len(at)) if at[i] >= onset]
    # use the readings strictly before / at-or-after the refined onset
    if len(pre_idx) < MIN_PRE_READINGS or len(post_idx) < MIN_POST_READINGS:
        res = rule_c(et, ez)
        if res is not None:
            return "insufficient_data", None
        return "no_change", None
    if pre_idx and at[pre_idx[-1]] - at[pre_idx[0]] < MIN_PRE_SPAN:
        return "no_change", None
    if post_idx and at[post_idx[-1]] - at[post_idx[0]] < MIN_POST_SPAN:
        res = rule_c(et, ez)
        if res is not None:
            return "insufficient_data", None
        return "no_change", None

    label = {"step": "step_stable", "rise": "sustained_rise",
             "spike": "spike_recovery"}[kind]
    return label, onset


def rule_c(et, ez):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings, whose tail is too short to confirm.
    Returns True when rule C applies, else None."""
    n = len(et)
    if n < 15:
        return None
    # baseline from the bulk of the series (excluding the final 8)
    base = median(ez[:-8]) if n > 8 else median(ez)
    # walk back from the end over the final elevated run (allowing an
    # isolated dip, as in refine_onset's rise walk-back)
    i = n - 1
    while i >= 0:
        if ez[i] > base + SHIFT_MIN:
            i -= 1
        elif (i + 1 < n and ez[i + 1] > base + SHIFT_MIN
                and i + 2 < n and ez[i + 2] > base + SHIFT_MIN
                and i - 1 >= 0 and ez[i - 1] > base + SHIFT_MIN):
            i -= 1
        else:
            break
    tail_start = i + 1
    tail_count = n - tail_start
    if tail_count < 2 or tail_count > 5:
        return None
    if tail_start == 0:
        return None
    # the departure must be only at the very end: the readings just
    # before the tail sit at baseline
    pre = ez[max(0, tail_start - 5):tail_start]
    if pre and median(pre) > base + SHIFT_MIN:
        return None
    # a return to an earlier high regime does not trigger C: the tail
    # must exceed the levels the series reached before it
    earlier = sorted(ez[:tail_start])
    if earlier:
        p95_earlier = earlier[min(len(earlier) - 1, int(0.95 * len(earlier)))]
        if median(ez[tail_start:]) <= p95_earlier + SHIFT_MIN:
            return None
    mid = 0.5 * (et[tail_start - 1] + et[tail_start])
    if et[-1] - mid < 7.0:
        return True
    return None


def refine_onset(kind, p, bins, et, ez):
    """Refine the change time on raw readings near the model boundary."""
    if kind == "step":
        s = p["split"]
        t_split = 0.5 * (bins[s - 1][0] + bins[s][0])
        pre, post = p["pre"], p["post"]
        # last reading before the split sitting at the pre level
        t_pre = None
        for i in range(len(et) - 1, -1, -1):
            if et[i] <= t_split and abs(ez[i] - pre) <= 0.12:
                t_pre = et[i]
                break
        # first reading at/after the split sitting at the post level
        t_post = None
        for i in range(len(et)):
            if et[i] >= t_split and abs(ez[i] - post) <= 0.12:
                t_post = et[i]
                break
        if t_pre is None or t_post is None or t_post <= t_pre:
            return t_split
        return 0.5 * (t_pre + t_post)
    if kind == "rise":
        # Two estimators, used in order of trust:
        # (a) the kink itself, when the fitted post-line matches the
        # readings just after the kink (a trustworthy changepoint);
        # (b) the exceedance onset: where the series leaves its
        # baseline envelope for good (the start of the permanent run
        # above U).  The kink alone places the onset too early when
        # the baseline carries two operating levels, because the upper
        # level already looks like the start of a rise; the exceedance
        # alone lags a slow smooth rise, where the kink is right.
        k = p["kink"]
        i0 = bins[k][3]
        tau_k = 0.5 * (et[i0 - 1] + et[i0]) if i0 > 0 else p["kink_t"]
        if "post_icept" in p:
            line_at_k = p["post_icept"] + p["post_slope"] * tau_k
            near = [ez[i] for i in range(len(et))
                    if tau_k <= et[i] <= tau_k + 5.0]
            if len(near) >= 3 and abs(median(near) - line_at_k) < 0.03:
                return tau_k
        tk = p["kink_t"]
        pre_z = [ez[i] for i in range(len(et)) if et[i] < tk]
        if len(pre_z) < 6:
            pre_z = ez[:6]
        l0 = median(pre_z)
        m = mad(pre_z)
        srt = sorted(pre_z)
        p95 = srt[min(len(srt) - 1, int(0.95 * len(srt)))]
        u = max(l0 + 2.0 * m, p95 + 0.03)
        # walk back from the end; a lone below-U reading between two
        # above-U readings is an isolated dip, not the end of the run
        i = len(et) - 1
        while i >= 0:
            if ez[i] > u:
                i -= 1
            elif (i + 1 < len(et) and ez[i + 1] > u and i + 2 < len(et)
                    and ez[i + 2] > u and i - 1 >= 0 and ez[i - 1] > u):
                i -= 1
            else:
                break
        start = i + 1
        if start <= 0 or start >= len(et):
            return tau_k
        return 0.5 * (et[start - 1] + et[start])
    if kind == "spike":
        a = p["start"]
        t_split = 0.5 * (bins[a - 1][0] + bins[a][0])
        pre, mid = p["pre"], p["mid"]
        t_pre = None
        for i in range(len(et) - 1, -1, -1):
            if et[i] <= t_split and abs(ez[i] - pre) <= 0.12:
                t_pre = et[i]
                break
        t_post = None
        for i in range(len(et)):
            if et[i] >= t_split and abs(ez[i] - mid) <= 0.15:
                t_post = et[i]
                break
        if t_pre is None or t_post is None or t_post <= t_pre:
            return t_split
        return 0.5 * (t_pre + t_post)
    return None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if label not in ("sustained_rise", "step_stable", "spike_recovery"):
        onset = None
    else:
        # onset must lie inside the inclusive input time range
        onset = min(max(onset, t[0]), t[-1])
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        sys.stderr.write("no .in file in %s\n" % in_dir)
        return 1
    for fn in names:
        stem = fn[:-3]
        out = process_file(os.path.join(in_dir, fn),
                           os.path.join(out_dir, stem + ".out"))
        sys.stderr.write("%s -> %s\n" % (fn, json.dumps(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
