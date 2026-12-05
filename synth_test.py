"""Synthetic hidden-test-like cases for the vibration classifier.

Generates series mimicking the observed dev data style (uneven sampling,
gaps, floor readings, glitches, transients, operating levels, cycles)
with known labels/onsets, then grades main.py against them with the
kit's checker.
"""
import json
import math
import os
import random
import subprocess
import sys

KIT = os.path.expanduser(
    "~/workspace/makefun/vib-kit/u-quick-pika-95-7579-vibration-trend-"
    "classification-8b5c2a08-kit")
CHECKER = os.path.join(KIT, "examples/reference/checker/main.ts")
WORK = "/tmp/vibsynth"
MAIN = os.path.expanduser("~/workspace/makefun/vibration-trend/main.py")


def sample_times(rng, n=90, span=90.0, gap=None, burst_end=True):
    """Uneven sample times over [0, span], optional mid gap."""
    ts = sorted(rng.uniform(0, span) for _ in range(n))
    if gap:
        g0, g1 = gap
        ts = [t for t in ts if t < g0 or t > g1]
    if burst_end:
        ts += [span - rng.uniform(0, 0.1) for _ in range(rng.randint(5, 10))]
        ts = sorted(ts)
    # dedupe near-identical times (keep strictly increasing)
    out = []
    for t in ts:
        if not out or t - out[-1] > 0.01:
            out.append(round(t, 4))
    return out


def noise(rng, sigma=0.05):
    return math.exp(rng.gauss(0, sigma))


def make_series(rng, base, times, shape, onset=None, level2=None,
                floor_spans=(), glitch_n=0, transient_at=(),
                two_levels=False, cycle_amp=0.0):
    """shape: flat | rise | step | spike. Returns values list."""
    vals = []
    for t in times:
        # floor periods
        if any(a <= t <= b for a, b in floor_spans):
            vals.append(round(rng.uniform(0.02, 0.2), 4))
            continue
        v = base * noise(rng)
        if two_levels and int(t // 7) % 2 == 0:
            v *= 1.25
        if cycle_amp:
            v *= (1 + cycle_amp * math.sin(2 * math.pi * t / 7.0))
        if shape == "rise" and onset is not None and t >= onset:
            # dev-1-like: an immediate ~18% jump at onset, then
            # exponential growth in log space
            v *= 1.18 * math.exp(0.02 * (t - onset))
        elif shape == "rise-smooth" and onset is not None and t >= onset:
            # smooth exponential from the baseline, no jump (hard case)
            v *= math.exp(0.019 * (t - onset))
        elif shape == "step" and onset is not None and t >= onset:
            v *= level2
        elif shape == "spike" and onset is not None:
            # triangular bump, 3 days wide, 1.8x peak
            if onset <= t <= onset + 3.0:
                f = 1.0 + 0.8 * math.sin(math.pi * (t - onset) / 3.0)
                v *= f
        vals.append(round(v, 4))
    # restart transients: brief elevation decaying after a floor span
    for t0 in transient_at:
        for i, t in enumerate(times):
            if t0 <= t <= t0 + 1.5:
                vals[i] = round(vals[i] * (1 + 0.6 * math.exp(-(t - t0))), 4)
    # isolated glitches
    for _ in range(glitch_n):
        i = rng.randrange(len(vals))
        vals[i] = round(vals[i] * rng.choice([3.0, 0.3]), 4)
    return vals


def write_case(name, times, values, label, onset):
    os.makedirs(f"{WORK}/in", exist_ok=True)
    os.makedirs(f"{WORK}/ref", exist_ok=True)
    with open(f"{WORK}/in/{name}.in", "w") as f:
        f.write(json.dumps({"timestamps": times, "values": values}) + "\n")
    with open(f"{WORK}/ref/{name}.out", "w") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def gen(seed):
    rng = random.Random(seed)
    cases = []

    def add(name, label, onset, **kw):
        times = sample_times(rng, gap=kw.pop("gap", None))
        vals = make_series(rng, kw.pop("base"), times, kw.pop("shape"),
                           onset=onset, **kw)
        write_case(name, times, vals, label, onset)
        cases.append(name)

    # sustained_rise variants
    add("syn-rise-1", "sustained_rise", 40.0, base=10.0, shape="rise")
    add("syn-rise-2", "sustained_rise", 25.0, base=2.0, shape="rise",
        floor_spans=[(50, 60)], glitch_n=2)
    # step variants
    add("syn-step-1", "step_stable", 55.0, base=5.0, shape="step",
        level2=1.6)
    add("syn-step-2", "step_stable", 45.0, base=8.0, shape="step",
        level2=3.5, gap=(30, 45), transient_at=[45.5])
    # spike variants
    add("syn-spike-1", "spike_recovery", 38.0, base=1.0, shape="spike")
    add("syn-spike-2", "spike_recovery", 60.0, base=20.0, shape="spike",
        floor_spans=[(10, 25)], glitch_n=1)
    # no_change variants
    add("syn-flat-1", "no_change", None, base=3.0, shape="flat",
        floor_spans=[(20, 40)], transient_at=[40.5], glitch_n=2)
    add("syn-flat-2", "no_change", None, base=12.0, shape="flat",
        two_levels=True, cycle_amp=0.05, gap=(15, 80))
    # insufficient: rule A (few active)
    ts = sample_times(rng, n=12, burst_end=False)
    vals = make_series(rng, 4.0, ts, "flat")
    write_case("syn-insuff-a", ts, vals, "insufficient_data", None)
    cases.append("syn-insuff-a")
    # insufficient: rule B (short span) - active only in last 10 days
    ts = sample_times(rng, n=40, span=90.0)
    vals = []
    for t in ts:
        if t < 80:
            vals.append(round(rng.uniform(0.02, 0.08), 4))
        else:
            vals.append(round(5.0 * noise(rng), 4))
    write_case("syn-insuff-b", ts, vals, "insufficient_data", None)
    cases.append("syn-insuff-b")
    # insufficient: rule C (exactly 3 elevated tail readings, tail < 7d)
    ts = sample_times(rng, n=70, burst_end=False)
    vals = [round(3.0 * noise(rng), 4) for _ in ts]
    ts += [87.0, 88.5, 89.5]
    vals += [round(9.0 * noise(rng), 4) for _ in range(3)]
    write_case("syn-insuff-c", ts, vals, "insufficient_data", None)
    cases.append("syn-insuff-c")
    # smooth slow rise (no jump) - measures the onset-lag risk
    add("syn-rise-smooth", "sustained_rise", 40.0, base=10.0,
        shape="rise-smooth")
    # low baseline + floor (ratio stress)
    add("syn-lowbase", "no_change", None, base=0.3, shape="flat",
        floor_spans=[(15, 35)], glitch_n=1)
    # big step without floor readings (4x)
    add("syn-step-big", "step_stable", 50.0, base=6.0, shape="step",
        level2=4.0)
    # rise with two operating levels
    add("syn-rise-levels", "sustained_rise", 45.0, base=9.0, shape="rise",
        two_levels=True)
    # spike with slow recovery (partial)
    add("syn-spike-3", "spike_recovery", 30.0, base=6.0, shape="spike",
        cycle_amp=0.03)
    return cases


def main():
    cases = gen(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    os.makedirs(f"{WORK}/out", exist_ok=True)
    env = dict(os.environ, MAKEFUN_INPUT_DIR=f"{WORK}/in",
               MAKEFUN_OUTPUT_DIR=f"{WORK}/out")
    r = subprocess.run([sys.executable, MAIN], env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("main.py failed:", r.stderr)
        return 1
    passed = 0
    for name in cases:
        ref = json.load(open(f"{WORK}/ref/{name}.out"))
        got = json.load(open(f"{WORK}/out/{name}.out"))
        c = subprocess.run(["node", CHECKER, f"{WORK}/in/{name}.in",
                            f"{WORK}/ref/{name}.out", f"{WORK}/out/{name}.out"],
                           capture_output=True, text=True)
        ok = c.returncode == 0
        passed += ok
        print(f"{name}: {'PASS' if ok else 'FAIL'} got={got} want={ref} "
              f"{c.stdout.strip()[:120]} {c.stderr.strip()[:120]}")
    print(f"passed {passed}/{len(cases)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
