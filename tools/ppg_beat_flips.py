# SPDX-License-Identifier: MIT
"""Single PPG beats placed one oximeter frame (33.3 ms) early or late, across the release.

    python tools/ppg_beat_flips.py scan --root R --cases 1,2,3 --scan SCAN --fit FIT --out part.jsonl
    python tools/ppg_beat_flips.py agg part*.jsonl --out DIR

Reads the per-beat series of the full-release sawtooth scan (SCAN = sawtooth_char/scan_full: R peaks and the PLETH
foot, steepest upstroke, peak and half-fall, the raw maxima and the frame clock) and the slips of the whole-release
rebuilt fit (FIT = examples_v3/slip_rebuild_fit/fit.jsonl), and the raw PLETH from the release (R) at the beats it
measures.

Events. For each of foot, upstroke and peak, e = (fiducial - R peak) minus the median of the 3 beats either side (ms).
A beat is displaced when all three move 18-45 ms the same way, the upstroke's e of the 3 beats either side stays
within 10 ms, and the RR intervals before and after it are within 10% of the median of the 8 around it. Eligible
beats meet all but the displacement. Controls: up to 20 eligible beats per recording with the upstroke within 3 ms
and foot and peak within 5 ms (random, seeded by the case number).

Position in the sawtooth. Where the fit has a sawtooth: teeth between consecutive kept slips of kind 'slip' in its
direction, 0.6-1.4 fitted tooth lengths apart. For a beat in a tooth: its phase (0 just after a slip, 1 just before
the next), the side (before: phase > 0.5), its distance from the nearer slip in ms of creep (phase or 1 - phase,
times one frame, assuming linear creep), and its direction against the slips (+1 the same way, -1 the other).
Zones: 'before_quarter' (before a slip, within a quarter frame of creep), 'after_2.5ms' (after a slip, within 2.5 ms),
'mid' (12.5 ms or more from either slip), 'between' (the rest), 'no_tooth'.

Shift along the pulse. Each beat's PLETH from 100 ms before its expected foot (the neighbours' median foot delay) to
0.6 RR after it, scaled foot 0 to peak 1. The times it crosses 10-95% on the rise and 95-20% on the fall, each from
its own R peak, minus the median of its 6 neighbours' times, in ms, signed by the event's direction (+ = the way the
beat is displaced). Rise shift: median over 15-90% on the rise; fall shift: median over 90-35% on the fall.
Classes: 'whole' (both above 15 ms), 'rise_only' (rise above 15, fall below 8), 'small' (rise 15 or less), 'other'.

How a shift ends. At each frame vertex after the peak (the local comb of the raw maxima within 150 s, the frame
clock's period), down to 30% of the pulse height: the vertex time minus the time the neighbours' median scaled curve
reaches the same level, in ms, signed as above.

agg writes DIR/summary.json and DIR/ppg_beat_flips.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pat import sample_times  # noqa: E402
from vitaldb_reader.errors import VitalFormatError  # noqa: E402
from vitaldb_reader.vital_file import read_vital  # noqa: E402

FS = 500.0
FRAME_MS = 1000 / 30
PPG = "SNUADC/PLETH"
UP = np.round(np.arange(0.10, 0.951, 0.05), 2)       # rise levels
DN = np.round(np.arange(0.95, 0.199, -0.05), 2)      # fall levels
RISE = slice(1, UP.size - 1)                         # 15-90% on the rise
FALL = slice(UP.size + 1, UP.size + DN.size - 3)     # 90-35% on the fall
N_CONTROL = 20
ZONES = ("before_quarter", "after_2.5ms", "mid", "between", "no_tooth")


def deviation(x: np.ndarray) -> np.ndarray:
    """x minus the median of the 3 values either side (NaN at the ends)."""
    out = np.full(x.size, np.nan)
    if x.size < 7:
        return out
    w = sliding_window_view(x, 7)
    out[3:-3] = w[:, 3] - np.median(np.delete(w, 3, axis=1), axis=1)
    return out


def find_events(z) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Indices and signs of displaced beats, the control candidates, and the number of eligible beats."""
    r = z["r_t"]
    e = [deviation((z[k] - r) * 1000) for k in ("foot", "up", "peak")]
    rr = np.diff(r)
    i = np.arange(8, r.size - 8)
    if i.size == 0:
        return np.array([], int), np.array([], int), np.array([], int), 0
    rm = np.array([np.median(rr[k - 4:k + 4]) for k in i])
    regular = (np.abs(rr[i - 1] / rm - 1) < 0.10) & (np.abs(rr[i] / rm - 1) < 0.10)
    with np.errstate(invalid="ignore"):
        nb = np.max(np.abs(np.vstack([e[1][i + d] for d in (-3, -2, -1, 1, 2, 3)])), axis=0)
        E = np.c_[e[0][i], e[1][i], e[2][i]]
        eligible = regular & (nb < 10) & np.all(np.isfinite(E), axis=1)
        sg = np.sign(E[:, 1])
        disp = eligible & np.all((sg[:, None] * E >= 18) & (sg[:, None] * E <= 45), axis=1)
        quiet = eligible & (np.abs(E[:, 1]) < 3) & (np.abs(E[:, 0]) < 5) & (np.abs(E[:, 2]) < 5)
    return i[disp], sg[disp].astype(int), i[quiet], int(eligible.sum())


def teeth(fit: dict) -> tuple[list[tuple[float, float]], int]:
    """The fit's complete teeth (consecutive kept slips in the sawtooth's direction) and that direction."""
    if not isinstance(fit, dict) or not fit.get("sawtooth") or not (fit.get("fit") or {}).get("L"):
        return [], 0
    L = fit["fit"]["L"]
    sg = 1 if fit.get("direction") == "up" else -1
    st = sorted(s["t"] for s in fit.get("slips", []) if s.get("kind") == "slip" and s.get("sign", sg) == sg)
    return [(a, b) for a, b in zip(st[:-1], st[1:]) if 0.6 * L <= b - a <= 1.4 * L], sg


def position(t: float, sign: int, tt: list[tuple[float, float]], saw: int) -> dict:
    for a, b in tt:
        if a < t < b:
            ph = (t - a) / (b - a)
            side = "before" if ph > 0.5 else "after"
            dist = (1 - ph) * FRAME_MS if side == "before" else ph * FRAME_MS
            if side == "before" and dist < FRAME_MS / 4:
                zone = "before_quarter"
            elif side == "after" and dist < 2.5:
                zone = "after_2.5ms"
            elif dist >= 12.5:
                zone = "mid"
            else:
                zone = "between"
            return {"zone": zone, "phase": round(ph, 4), "side": side, "dist_ms": round(dist, 3),
                    "direction": int(sign * saw), "tooth_s": round(b - a, 1)}
    return {"zone": "no_tooth"}


def crossings(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Times (s) at which the scaled pulse x first crosses each rise level before its peak and each fall level after."""
    ip = int(np.argmax(x))
    out = np.full(UP.size + DN.size, np.nan)
    i0 = int(np.argmin(x[:ip + 1])) if ip > 0 else 0
    for j, lv in enumerate(UP):
        k = np.flatnonzero(x[i0:ip + 1] >= lv)
        if k.size and k[0] > 0:
            a = i0 + k[0]
            out[j] = t[a - 1] + (lv - x[a - 1]) / (x[a] - x[a - 1]) * (t[a] - t[a - 1])
    for j, lv in enumerate(DN):
        k = np.flatnonzero(x[ip:] <= lv)
        if k.size and k[0] > 0:
            a = ip + k[0]
            out[UP.size + j] = t[a - 1] + (x[a - 1] - lv) / (x[a - 1] - x[a]) * (t[a] - t[a - 1])
    return out


class Pulses:
    """The PLETH of one recording, cut into scaled pulses around given beats."""

    def __init__(self, tp: np.ndarray, x: np.ndarray, z):
        self.tp, self.x, self.r, self.foot = tp, x, z["r_t"], z["foot"]
        fc = z["frame_clock"].item()
        fc = json.loads(fc) if isinstance(fc, str) else fc
        self.P = FS / 30 * (1 + fc["ppm"] * 1e-6)
        self.pa = int(z["ppg_first_index"])
        self.rm = z["rawmax"].astype(float)

    def window(self, j: int):
        nb = [q for q in range(j - 3, j + 4) if q != j and 0 <= q < self.r.size]
        df = np.nanmedian(self.foot[nb] - self.r[nb]) if nb else np.nan
        if not np.isfinite(df) or j + 1 >= self.r.size:
            return None
        a = np.searchsorted(self.tp, self.r[j] + df - 0.10)
        b = np.searchsorted(self.tp, self.r[j] + df + 0.60 * (self.r[j + 1] - self.r[j]))
        if b - a < 50:
            return None
        xx = self.x[a:b]
        ip = int(np.argmax(xx))
        lo, hi = float(np.min(xx[:ip + 1])), float(xx[ip])
        if not np.isfinite(hi - lo) or hi - lo <= 0:
            return None
        return a, b, lo, hi, ip

    def scaled(self, j: int, w):
        a, b, lo, hi, _ = w
        return self.tp[a:b] - self.r[j], (self.x[a:b] - lo) / (hi - lo)

    def profile(self, k: int, sign: int):
        """Shift at each level against the 6 neighbours (ms, signed), and the shift at each frame vertex on the fall."""
        w = self.window(k)
        nbw = [(q, self.window(q)) for q in range(k - 3, k + 4) if q != k]
        nbw = [(q, v) for q, v in nbw if v is not None]
        if w is None or len(nbw) < 4:
            return None
        me = crossings(*self.scaled(k, w))
        med = np.nanmedian(np.vstack([crossings(*self.scaled(q, v)) for q, v in nbw]), axis=0)
        prof = sign * (me - med) * 1000
        # the neighbours' median scaled falling curve, and the beat's frame vertices after its peak
        grid = np.arange(0.0, 1.6, 0.001)
        G = np.nanmedian(np.vstack([np.interp(grid, *self.scaled(q, v), left=np.nan, right=np.nan) for q, v in nbw]), axis=0)
        vfall = []
        if np.isfinite(G).sum() > 10:
            gp = int(np.nanargmax(G))
            gt, gf = grid[gp:], G[gp:]
            ok = np.isfinite(gf)
            gt, gf = gt[ok], np.minimum.accumulate(gf[ok])
            m = (self.rm >= 0) & (np.abs(self.r - self.r[k]) < 150)
            if m.sum() >= 20 and gt.size > 2:
                zz = np.exp(2j * np.pi * self.rm[m] / self.P).mean()
                ref = (np.angle(zz) / (2 * np.pi)) % 1 * self.P
                a, b, lo, hi, ip = w
                n_pk = a + ip + self.pa
                nk = ref + (np.ceil((n_pk - ref) / self.P) + np.arange(12)) * self.P - self.pa
                if nk[-1] < self.x.size - 1:
                    tv = np.interp(nk, np.arange(self.x.size), self.tp) - self.r[k]
                    yv = (np.interp(nk, np.arange(self.x.size), self.x) - lo) / (hi - lo)
                    for t_, y_ in zip(tv, yv):
                        if y_ < 0.30:
                            break
                        if y_ <= 0.97:
                            vfall.append(round(float(sign * (t_ - np.interp(-y_, -gf, gt)) * 1000), 2))
        return prof, vfall


def classify(rise: float, fall: float) -> str:
    if not np.isfinite(rise):
        return "other"
    if rise <= 15:
        return "small"
    if np.isfinite(fall) and fall > 15:
        return "whole"
    if np.isfinite(fall) and fall < 8:
        return "rise_only"
    return "other"


def scan_case(a, c: int, fits: dict) -> dict:
    npz = Path(a.scan) / f"{c:04d}.npz"
    if not npz.exists():
        return {"case": c, "skip": "not in the sawtooth scan"}
    z = np.load(npz, allow_pickle=True)
    ev, sg, quiet, eligible = find_events(z)
    out = {"case": c, "beats": int(z["r_t"].size), "eligible": eligible, "events": [], "controls": []}
    tt, saw = teeth(fits.get(c, {}))
    out["teeth"] = len(tt)
    rng = np.random.default_rng(c)
    ctrl = rng.choice(quiet, min(N_CONTROL, quiet.size), replace=False) if quiet.size else quiet
    if ev.size == 0 and ctrl.size == 0:
        return out
    v = read_vital(Path(a.root) / "vital_files" / f"{c:04d}.vital", track_names={PPG})
    tr = v.tracks.get(PPG)
    if tr is None or not tr.record_times.size:
        out["skip"] = "no PLETH in the file"
        return out
    pl = Pulses(sample_times(tr), np.asarray(tr.physical(), dtype=np.float64), z)
    r = z["r_t"]
    for k, s in zip(ev, sg):
        row = {"t": round(float(r[k]), 3), "sign": int(s), **position(float(r[k]), int(s), tt, saw)}
        p = pl.profile(int(k), int(s))
        if p is not None:
            prof, vfall = p
            rise, fall = float(np.nanmedian(prof[RISE])), float(np.nanmedian(prof[FALL]))
            row.update({"rise_ms": round(rise, 2), "fall_ms": round(fall, 2), "class": classify(rise, fall),
                        "profile": [None if not np.isfinite(q) else round(float(q), 2) for q in prof], "vertex_fall": vfall})
        out["events"].append(row)
    for k in ctrl:
        p = pl.profile(int(k), 1)
        if p is not None:
            out["controls"].append([None if not np.isfinite(q) else round(float(q), 2) for q in p[0]])
    return out


def scan(a) -> None:
    fits = {}
    for line in open(a.fit):
        q = json.loads(line)
        fits[int(q["case"])] = q.get("real") or {}
    out = Path(a.out)
    done = {json.loads(l)["case"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    with open(out, "a") as fh:
        for c in [int(x) for x in a.cases.split(",") if x]:
            if c in done:
                continue
            try:
                r = scan_case(a, c, fits)
            except (OSError, VitalFormatError) as err:   # an unreadable file skips its case; anything else stops the run
                r = {"case": c, "error": f"{type(err).__name__}: {err}"[:300]}
            fh.write(json.dumps(r) + "\n")
            fh.flush()


def q(v, p=(10, 25, 50, 75, 90)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [round(float(x), 3) for x in np.percentile(v, p)] if v.size else None


def agg(a) -> None:
    rows = [json.loads(l) for p in a.parts for l in open(p) if l.strip()]
    rows.sort(key=lambda r: r["case"])
    done = [r for r in rows if "error" not in r and "skip" not in r]
    ev = [e for r in done for e in r["events"]]
    prof = [e for e in ev if "profile" in e]
    ctrl = np.array([c for r in done for c in r["controls"]], dtype=float)
    S = {"recordings": len(rows), "errors": sum("error" in r for r in rows), "skipped": sum("skip" in r for r in rows),
         "eligible_beats": sum(r["eligible"] for r in done), "events": len(ev), "events_with_profile": len(prof),
         "controls": int(ctrl.shape[0]) if ctrl.size else 0,
         "events_per_1000_eligible": round(1000 * len(ev) / max(1, sum(r["eligible"] for r in done)), 3),
         "late_share": round(float(np.mean([e["sign"] > 0 for e in ev])), 3) if ev else None,
         "recordings_with_teeth": sum(r.get("teeth", 0) > 0 for r in done),
         "levels": {"rise": UP.tolist(), "fall": DN.tolist()}}
    if ctrl.size:
        S["control_profile_median_ms"] = [round(float(x), 2) for x in np.nanmedian(ctrl, axis=0)]
        S["control_rise_ms_quantiles"] = q(np.nanmedian(ctrl[:, RISE], axis=1))
    S["by_zone"] = {}
    for zn in ZONES:
        E = [e for e in prof if e.get("zone") == zn]
        if not E:
            continue
        cls = [e["class"] for e in E]
        d = {"events": len(E), "class_share": {c: round(cls.count(c) / len(E), 3) for c in ("whole", "rise_only", "small", "other")}}
        if zn not in ("no_tooth",):
            d["same_way_share"] = round(float(np.mean([e.get("direction", 0) > 0 for e in E])), 3)
        for c in ("whole", "rise_only"):
            R = [e["rise_ms"] / FRAME_MS for e in E if e["class"] == c]
            if R:
                d[f"{c}_rise_frames_quantiles"] = q(R)
        W_ = [e["fall_ms"] - e["rise_ms"] for e in E if e["class"] == "whole"]
        if W_:
            d["whole_fall_minus_rise_ms_quantiles"] = q(W_, (25, 50, 75))
        P = np.array([[np.nan if v is None else v for v in e["profile"]] for e in E], float)
        d["profile_median_ms"] = [round(float(x), 2) for x in np.nanmedian(P, axis=0)]
        S["by_zone"][zn] = d
    # how rise-only shifts end: shift at each fall vertex as a share of the rise shift
    RO = [e for e in prof if e["class"] == "rise_only" and len(e.get("vertex_fall", [])) >= 3]
    if RO:
        V = np.full((len(RO), 12), np.nan)
        widths, drops = [], []
        for i, e in enumerate(RO):
            v = np.array(e["vertex_fall"], float) / e["rise_ms"]
            V[i, :v.size] = v
            hi_, lo_ = np.flatnonzero(v >= 0.8), np.flatnonzero(v <= 0.2)
            if lo_.size:
                end = lo_[0]
                start = hi_[hi_ < end][-1] if (hi_ < end).any() else -1
                widths.append(int(end - start))
            vv = np.r_[1.0, v]
            drops.append(float(np.max(vv[:-1] - vv[1:])))
        S["rise_only_end"] = {"events": len(RO), "vertex_share_of_rise_mean": [round(float(x), 3) for x in np.nanmean(V, axis=0)],
                              "vertex_share_of_rise_median": [round(float(x), 3) for x in np.nanmedian(V, axis=0)],
                              "frames_to_return_share": {str(w): round(widths.count(w) / len(widths), 3) for w in sorted(set(widths))},
                              "largest_single_drop_quartiles": q(drops, (25, 50, 75))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    figure(prof, ctrl, out / "ppg_beat_flips.png")
    print(json.dumps({k: v for k, v in S.items() if k not in ("by_zone", "levels", "control_profile_median_ms")}, indent=1))


def figure(prof: list, ctrl: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"↑{v:.0%}" for v in UP] + [f"↓{v:.0%}" for v in DN]
    xx = np.arange(len(labels))
    cols = {"before_quarter": "C3", "after_2.5ms": "C2", "mid": "C0", "between": "C4", "no_tooth": "0.5"}
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.6))
    for zn in ZONES:
        E = [e for e in prof if e.get("zone") == zn]
        if len(E) < 20:
            continue
        P = np.array([[np.nan if v is None else v for v in e["profile"]] for e in E], float)
        ax[0].plot(xx, np.nanmedian(P, axis=0), color=cols[zn], lw=1.4, label=f"{zn} ({len(E):,})")
    if ctrl.size:
        q1, q2, q3 = np.nanpercentile(ctrl, [25, 50, 75], axis=0)
        ax[0].fill_between(xx, q1, q3, color="k", alpha=0.12)
        ax[0].plot(xx, q2, "k-", lw=1, label=f"ordinary beats ({ctrl.shape[0]:,})")
    ax[0].axhline(FRAME_MS, color="C3", ls="--", lw=0.6)
    ax[0].axvline(UP.size - 0.5, color="k", lw=0.5)
    ax[0].set_xticks(xx[::2])
    ax[0].set_xticklabels(labels[::2], fontsize=7, rotation=60)
    ax[0].set_ylabel("shift against the 6 neighbours (ms)")
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("A. median shift along the pulse by zone of the tooth (rise | fall); dashed = one frame", fontsize=9)
    b = np.arange(-0.4, 1.8, 0.03)
    for zn in ("before_quarter", "after_2.5ms", "mid", "no_tooth"):
        R = [e["rise_ms"] / FRAME_MS for e in prof if e.get("zone") == zn]
        if len(R) >= 20:
            ax[1].hist(R, b, histtype="step", density=True, color=cols[zn], lw=1.3, label=f"{zn} ({len(R):,})")
    ax[1].axvline(1, color="C3", ls="--", lw=0.6)
    ax[1].set_xlabel("shift of the rise (frames)")
    ax[1].set_ylabel("density")
    ax[1].legend(fontsize=7, frameon=False)
    ax[1].set_title("B. size of the rise shift by zone", fontsize=9)
    RO = [e for e in prof if e["class"] == "rise_only" and len(e.get("vertex_fall", [])) >= 3]
    if RO:
        V = np.full((len(RO), 12), np.nan)
        for i, e in enumerate(RO):
            v = np.array(e["vertex_fall"], float) / e["rise_ms"]
            V[i, :v.size] = v
        n = np.sum(np.isfinite(V), axis=0)
        m = np.nanmean(V, axis=0)
        se = np.nanstd(V, axis=0) / np.sqrt(np.maximum(n, 1))
        k = n >= 20
        ax[2].errorbar(np.arange(12)[k], m[k], yerr=1.96 * se[k], fmt="o-", color="C0", capsize=2)
        ax[2].axhline(1, color="k", lw=0.4)
        ax[2].axhline(0, color="k", lw=0.4)
        ax[2].set_xlabel("frame vertices after the peak")
        ax[2].set_ylabel("shift as a share of the rise shift (mean, 95% CI)")
        ax[2].set_title(f"C. how rise-only shifts end ({len(RO):,} beats)", fontsize=9)
    fig.suptitle("Single PPG beats displaced by one frame: where along the pulse, and where in the sawtooth", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    for k in ("--root", "--cases", "--scan", "--fit", "--out"):
        s.add_argument(k, required=True)
    g = sub.add_parser("agg")
    g.add_argument("parts", nargs="+")
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    scan(a) if a.cmd == "scan" else agg(a)


if __name__ == "__main__":
    main()
