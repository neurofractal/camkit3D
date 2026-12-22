#!/usr/bin/env python3
"""
Learn each camera's start delay for the phase-aligned start.

``MultiCamRecorder(start_mode="sequential")`` opens every camera at the
instant that puts its pictures in step with the first camera. To do that it
needs each camera's start delay (the time from opening a camera to its
capture phase, wrapped to one frame), which it learns from past connects.
The delay depends on which cameras were opened before, so a new camera set
or order starts with nothing learned, and the recorder falls back to
``"sequential_classic"`` until it has 3 starts per camera.

This script connects and disconnects the cameras a number of times, learning
the delays as it goes, then shows what was learned and how well aligned each
connect was, and offers to run more connects. Nothing is recorded to disk except the learned delays
(``~/.camkit3d/camera_capture_latency.json``) and a summary plot.

Examples:
  python learn_camera_delays.py                      # cameras 0-4, 8 connects
  python learn_camera_delays.py --cameras 0 1 2 3    # a different set
  python learn_camera_delays.py --reset              # wipe all learned delays, relearn
  python learn_camera_delays.py --show               # just show what is learned
"""

import argparse
import logging
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

from camkit3d.recorder import (DEFAULT_FRAME_PERIOD_S, DEFAULT_LATENCY_CACHE, MultiCamRecorder,
                               learned_start_latencies)

PERIOD_MS = DEFAULT_FRAME_PERIOD_S * 1e3
GOOD_MS, OK_MS = 10.0, 15.0           # spread colour bands
STEADY_MS, WOBBLY_MS = 2.5, 4.5       # start-delay SD bands

# --------------------------------------------------------------------------- terminal styling
USE_COLOUR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code):
    return (lambda s: f"\033[{code}m{s}\033[0m") if USE_COLOUR else (lambda s: str(s))


bold, dim, red, green, yellow, cyan, magenta = (_c(x) for x in ("1", "2", "31", "32", "33", "36", "35"))
CAM_COLOURS = [cyan, magenta, yellow, green, red, lambda s: bold(cyan(s)), lambda s: bold(magenta(s))]


def cam_col(i, s):
    return CAM_COLOURS[i % len(CAM_COLOURS)](s)


def rate(v, good, ok):
    return green if v <= good else yellow if v <= ok else red


def rule(title=""):
    width = 72
    if title:
        print("\n" + bold(f"── {title} ") + dim("─" * max(0, width - len(title) - 4)))
    else:
        print(dim("─" * width))


# --------------------------------------------------------------------------- small text charts
def offsets_line(offsets, order, width=51):
    """One frame (-half..+half) as a line, each camera drawn at its offset."""
    half = PERIOD_MS / 2
    mid = (width - 1) // 2
    cells = [dim("·")] * width
    cells[mid] = dim("┊")
    taken = set()
    for i, cid in enumerate(order):
        v = offsets.get(str(cid))
        if v is None:
            continue
        pos = int(round((v + half) / PERIOD_MS * (width - 1)))
        for step in (0, 1, -1, 2, -2, 3, -3, 4, -4):   # cameras < 1 ms apart: nudge to a free cell
            p = min(max(pos + step, 0), width - 1)
            if p not in taken:
                break
        taken.add(p)
        cells[p] = cam_col(i, bold(str(cid)))
    return "".join(cells)


def strip(obs_ms, centre_ms, width=51):
    """Observations across one frame (0..period) as a density strip, with the
    learned value marked."""
    counts = np.zeros(width, int)
    for o in obs_ms:
        counts[min(int(o / PERIOD_MS * width), width - 1)] += 1
    glyph = lambda n: dim("·") if n == 0 else "∘" if n == 1 else "●" if n < 4 else bold("█")
    cells = [glyph(n) for n in counts]
    cells[min(int(centre_ms / PERIOD_MS * width), width - 1)] = bold(cyan("┃"))
    return "".join(cells)


def hbar(v, vmax, width=34):
    n = v / vmax * width
    full = int(n)
    part = " ▏▎▍▌▋▊▉"[int((n - full) * 8)]
    return ("█" * full + (part if part != " " else "")).ljust(width)


# --------------------------------------------------------------------------- main steps
def show_learned(cameras, cache):
    info = learned_start_latencies(cameras, cache)
    rule("Learned start delays")
    print(f"  camera order {bold(cameras)}  ·  camera {cameras[0]} is the reference (needs no delay)")
    print(dim(f"  {'':10s}{'delay':>9s}{'SD':>8s}{'starts':>8s}   0 ms{' ' * 39}{PERIOD_MS:.1f} ms"))
    for i, cid in enumerate(cameras[1:], start=1):
        v = info.get(cid)
        name = cam_col(i, f"camera {cid}")
        if v is None:
            print(f"  {name}  {red('not learned yet')}")
            continue
        sd = rate(v["sd_ms"], STEADY_MS, WOBBLY_MS)(f"{v['sd_ms']:5.1f}")
        n = f"{v['n']:>4d}" if v["learned"] else yellow(f"{v['n']:>4d}")
        print(f"  {name}  {v['latency_ms']:6.1f} ms {sd} ms {n}     {strip(v['observations_ms'], v['latency_ms'])}")
    print(dim("  ┃ learned delay   ∘ one start   ● 2-3   █ 4+   SD: ") +
          green("steady") + dim(" ≤ 2.5 ms, ") + yellow("wobbly") + dim(" ≤ 4.5, ") + red("unsteady"))
    return info


def learn(cameras, cycles, fps, cache, retries, tolerance, history):
    """Run ``cycles`` connects, appending each spread to ``history``."""
    first = len(history) + 1
    last = len(history) + cycles
    rule(f"Learning: connects {first}-{last} of cameras {cameras}" if first > 1
         else f"Learning: {cycles} connects of cameras {cameras}")
    print(dim("  Each connect opens the cameras at their scheduled instants, measures where\n"
              "  each one's pictures land, and stores the start delay for next time.\n"))
    print(dim(f"  {'':9s}{'offsets vs camera ' + str(cameras[0]) + ' (one frame wide)':^51s}   spread"))
    print(dim(f"  {'':9s}-{PERIOD_MS / 2:.0f} ms{' ' * 18}0{' ' * 17}+{PERIOD_MS / 2:.0f} ms"))
    out_dir = tempfile.mkdtemp(prefix="camkit3d_learn_")
    for k in range(first, last + 1):
        rec = MultiCamRecorder(camera_ids=list(cameras), fps=fps, base_output_dir=out_dir, use_datapixx=False,
                               start_mode="sequential", require_learned=False,
                               align_retries=retries, align_tolerance_ms=tolerance,
                               latency_cache=str(cache) if cache else None)
        try:
            res = rec.connect_cameras()
            al = rec.start_alignment or {}
            offs = al.get("offsets_ms", {})
            spread = al.get("spread_ms", float("nan"))
            missing = [c for c in cameras if not res.get(c)]
            restarted = al.get("restarted", [])
            note = ""
            if missing:
                note += red(f"  camera(s) {missing} failed")
            if restarted:
                note += dim(f"  restarted {restarted}")
            sp = rate(spread, GOOD_MS, OK_MS)(f"{spread:5.1f} ms") if np.isfinite(spread) else red("  n/a  ")
            took = dim("%.1f s" % al.get("connect_time_s", 0))
            print(f"  {dim(f'{k:>2d}/{last}')}    {offsets_line(offs, cameras)}   {sp} {took}{note}",
                  flush=True)
            history.append(spread)
        finally:
            rec.disconnect_cameras()
        time.sleep(1.0)


def show_history(history):
    if not history:
        return
    rule("Alignment per connect")
    vmax = max(OK_MS + 5, np.nanmax(history))
    goal = int(GOOD_MS / vmax * 34)
    for k, v in enumerate(history, start=1):
        if not np.isfinite(v):
            print(f"  {k:>3d}  {red('no result')}")
            continue
        bar = hbar(v, vmax)
        print(f"  {k:>3d}  {rate(v, GOOD_MS, OK_MS)(bar)} {v:5.1f} ms")
    print(f"       {' ' * goal}{dim('↑ 10 ms goal')}")
    last = [v for v in history[-4:] if np.isfinite(v)]
    if last:
        good = sum(v <= GOOD_MS for v in last)
        print(f"\n  Last {len(last)} connects: {good}/{len(last)} under {GOOD_MS:.0f} ms "
              f"(median {np.median(last):.1f} ms)")


def verdict(cameras, info):
    rule("Verdict")
    unlearned = [c for c, v in info.items() if not (v and v["learned"])]
    wobbly = [c for c, v in info.items() if v and v["sd_ms"] > WOBBLY_MS]
    if unlearned:
        print(f"  {red('✗')} Camera(s) {unlearned} still need learning: "
              f"MultiCamRecorder will use start_mode='sequential_classic'. Run more cycles.")
    else:
        print(f"  {green('✓')} All cameras learned: MultiCamRecorder(camera_ids={list(cameras)}, "
              f"start_mode='sequential') will use the phase-aligned start.")
    if wobbly:
        print(f"  {yellow('!')} Camera(s) {wobbly} start unsteadily; the recorder restarts them "
              f"when they land too far out.")
    print(dim(f"  Keep camera_ids in this order: the delays depend on what was opened before."))


def save_plot(cameras, info, history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    rng = np.random.default_rng(0)
    rows = [c for c in cameras[1:] if info.get(c)]
    for y, cid in enumerate(rows):
        v = info[cid]
        obs = np.asarray(v["observations_ms"])
        a1.scatter(obs, y + rng.uniform(-0.18, 0.18, len(obs)), s=22, alpha=0.6, color="#257de0", lw=0)
        a1.plot([v["latency_ms"]] * 2, [y - 0.32, y + 0.32], color="#e0115f", lw=2.5)
        a1.text(PERIOD_MS + 0.6, y, f"{v['latency_ms']:.1f} ms ± {v['sd_ms']:.1f}  (n={v['n']})",
                va="center", fontsize=9)
    a1.set_yticks(range(len(rows)), [f"camera {c}" for c in rows])
    a1.set_xlim(0, PERIOD_MS)
    a1.invert_yaxis()
    a1.set_xlabel("start delay (ms, wrapped to one frame)")
    a1.set_title(f"Learned start delays, camera order {list(cameras)}", loc="left", fontsize=11)
    a1.grid(axis="x", color="#e3e7ef")
    a1.spines[["top", "right"]].set_visible(False)
    if history:
        h = np.asarray(history, float)
        cols = ["#2ca02c" if v <= GOOD_MS else "#e6a700" if v <= OK_MS else "#d62728" for v in h]
        a2.bar(range(1, len(h) + 1), h, color=cols, width=0.7)
        a2.axhline(GOOD_MS, color="#5a6275", ls="--", lw=1)
        a2.text(len(h) + 0.4, GOOD_MS, "10 ms goal", va="bottom", ha="right", fontsize=9, color="#5a6275")
        a2.set_xlabel("connect")
        a2.set_ylabel("spread across cameras (ms)")
        a2.set_title("Alignment per connect", loc="left", fontsize=11)
        a2.spines[["top", "right"]].set_visible(False)
    else:
        a2.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ask_more() -> int:
    """Ask how many more connects to run; 0 = finish."""
    if not sys.stdin.isatty():
        return 0
    while True:
        try:
            ans = input(bold("\n  Run more connects? ") +
                        dim("Enter a number (e.g. 4), or press Enter to finish: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not ans or ans.lower() in ("n", "no", "q", "0"):
            return 0
        if ans.lower() in ("y", "yes"):
            return 4
        if ans.isdigit():
            return int(ans)
        print(dim("  Please enter a number, or press Enter."))


def main():
    p = argparse.ArgumentParser(description="Learn camera start delays for the phase-aligned start.",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("Examples:")[1].join(["Examples:", ""]))
    p.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                   help="camera ids, in the order you use in MultiCamRecorder (default 0 1 2 3 4)")
    p.add_argument("--cycles", type=int, default=8, help="connects to run (default 8, ~13 s each)")
    p.add_argument("--fps", type=float, default=29.5)
    p.add_argument("--reset", action="store_true",
                   help="wipe the whole learned-delay file first (a backup is kept as .bak)")
    p.add_argument("--show", action="store_true", help="only show what is learned; don't open cameras")
    p.add_argument("--retries", type=int, default=0,
                   help="restart rounds per connect (default 0: measure the scheduled start as it lands)")
    p.add_argument("--tolerance", type=float, default=6.0, help="restart tolerance in ms (with --retries)")
    p.add_argument("--cache", type=Path, default=None, help=f"cache file (default {DEFAULT_LATENCY_CACHE})")
    p.add_argument("--plot", type=Path, default=Path.home() / ".camkit3d" / "camera_delays.png",
                   help="where to save the summary plot (default ~/.camkit3d/camera_delays.png)")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-prompt", action="store_true", help="don't offer more connects at the end")
    a = p.parse_args()

    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.WARNING)   # the recorder logs every step at INFO
    cameras = list(a.cameras)
    if len(cameras) < 2:
        p.error("need at least 2 cameras")

    print(bold("\nCamKit3D · camera start-delay learning"))
    print(dim(f"  cache: {a.cache or DEFAULT_LATENCY_CACHE}"))
    cache_file = Path(a.cache) if a.cache else DEFAULT_LATENCY_CACHE
    if a.reset and not a.show and cache_file.exists():
        backup = cache_file.with_suffix(cache_file.suffix + ".bak")
        shutil.copy2(cache_file, backup)
        cache_file.unlink()
        print(yellow(f"  Reset: all learned delays wiped (backup: {backup})."))

    history = []
    cycles = 0 if a.show else a.cycles
    if not a.show:
        show_learned(cameras, a.cache)
    while True:
        if cycles > 0:
            try:
                learn(cameras, cycles, a.fps, a.cache, a.retries, a.tolerance, history)
            except KeyboardInterrupt:
                print(yellow("\n  Stopped. What was learned so far is kept."))
            show_history(history)
        info = show_learned(cameras, a.cache)
        verdict(cameras, info)
        if not a.no_plot and any(info.values()):
            save_plot(cameras, info, history, a.plot)
            print(dim(f"\n  Plot saved to {a.plot}"))
        cycles = 0 if (a.show or a.no_prompt) else ask_more()
        if cycles <= 0:
            break
    print()


if __name__ == "__main__":
    main()
