"""Toy illustration on synthetic data: smoothing bandwidth vs welfare regret.

Inspired by Koch et al., Policy Learning with Weak Signals (arXiv:2610.10167).

This is a small toy illustration on synthetic data that the script generates
itself. It does not reproduce or test anything in that paper. Every number
below (cell counts, effect sizes, noise levels, bandwidths) is the toy's own.

Setup (toy):
  * K covariate cells at x_k = (k + 0.5) / K on [0, 1].
  * A smooth made-up treatment effect tau(x) that changes sign.
  * Each cell reports tau_hat_k = tau_k + sigma_k * noise, with sigma_k in
    [0.7, 1.3]. The noise does not shrink as K grows, so per-cell
    signal-to-noise stays bounded (below about 0.5 here).
  * Welfare weights p_k proportional to (1 + x_k).

Rules compared, all of the form "treat cell k if an estimate is positive":
  * none:   each cell uses only its own estimate (no sharing).
  * kernel: precision-weighted Gaussian kernel smoother with bandwidth h.
  * pool:   one pooled estimate for all cells (treat all or none).

How regret is computed:
  Every estimate a rule thresholds is a fixed linear combination of the
  independent Gaussian cell estimates, so it is itself Gaussian with a mean
  and sd the script computes exactly. The probability that a rule treats cell
  k is Phi(mean_k / sd_k), so the expected regret over noisy datasets has a
  closed form. The script uses that exact expectation (what an average over
  many simulated datasets converges to) instead of a finite Monte Carlo
  average, which would be too slow in pure Python at K = 1600. As a
  cross-check it also simulates 200 noisy datasets at K = 100 and prints the
  Monte Carlo averages next to the exact values.

The reported best bandwidth is picked using the TRUE effects, which no real
analyst has. It is an oracle choice inside the toy, used only to show where
the regret curve bottoms out.

Requirements: Python 3 standard library only (no third-party packages).
The figure is drawn by a small built-in PNG writer.

Run from the repo root:  python3 src/run_demo.py
"""

import json
import math
import operator
import os
import random
import struct
import time
import zlib

SEED = 20261210
K_LIST = (100, 400, 1600)
REPS = 200            # simulated datasets for the K = 100 Monte Carlo check
MC_CHECK_K = 100
N_BANDWIDTHS = 12
BANDWIDTHS = tuple(0.003 * 100.0 ** (i / (N_BANDWIDTHS - 1))
                   for i in range(N_BANDWIDTHS))
EFFECT_SCALE = 0.3
EFFECT_SHIFT = 0.05
SIGMA_LO, SIGMA_HI = 0.7, 1.3
KERNEL_REACH = 12.0   # kernel cut at 12 h, where exp(-72) is below float precision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")

_mul = operator.mul


# ---------------------------------------------------------------------------
# Toy model
# ---------------------------------------------------------------------------

def true_effect(x):
    """Smooth toy treatment effect, positive on a bit more than half of [0, 1]."""
    return EFFECT_SCALE * math.sin(2.0 * math.pi * x) + EFFECT_SHIFT


def phi_cdf(z):
    """Standard normal CDF."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def make_cells(K):
    """Build the K toy cells: features, true effects, noise sds, welfare weights."""
    rng = random.Random(SEED + K)
    x = [(k + 0.5) / K for k in range(K)]
    tau = [true_effect(v) for v in x]
    sigma = [rng.uniform(SIGMA_LO, SIGMA_HI) for _ in range(K)]
    w = [1.0 + v for v in x]
    total = sum(w)
    p = [v / total for v in w]
    return x, tau, sigma, p


def optimal_value(tau, p):
    """V* = sum_k p_k max(tau_k, 0), the value of treating exactly the right cells."""
    return sum(pk * max(tk, 0.0) for pk, tk in zip(p, tau))


def expected_relative_regret(treat_prob, tau, p, v_star):
    """(V* - E[V(pi)]) / V*, with E[V(pi)] = sum_k p_k tau_k P(treat k)."""
    value = sum(pk * tk * qk for pk, tk, qk in zip(p, tau, treat_prob))
    return (v_star - value) / v_star


def kernel_treat_probs(tau, sigma, h):
    """P(smoothed estimate > 0) for each cell, exactly.

    Smoothed estimate: s_k = sum_j W_kj tau_hat_j with
    W_kj = g(x_k - x_j) prec_j / D_k,  D_k = sum_j g(x_k - x_j) prec_j,
    g a Gaussian kernel with bandwidth h and prec_j = 1 / sigma_j^2.
    s_k is Gaussian with mean sum_j W_kj tau_j and variance
    sum_j W_kj^2 sigma_j^2 = sum_j g^2 prec_j / D_k^2.
    Cells sit on a uniform grid, so g depends only on the index gap.
    """
    K = len(tau)
    prec = [1.0 / (s * s) for s in sigma]
    a = [pr * t for pr, t in zip(prec, tau)]
    reach = min(K - 1, int(KERNEL_REACH * h * K) + 1)
    g = [math.exp(-0.5 * (d / (K * h)) ** 2) for d in range(reach + 1)]
    gfull = g[:0:-1] + g          # index i <-> offset j - k = i - reach
    g2full = [v * v for v in gfull]
    probs = []
    for k in range(K):
        lo = max(0, k - reach)
        hi = min(K, k + reach + 1)
        a0, a1 = lo - k + reach, hi - k + reach
        g_s, g2_s, pr_s = gfull[a0:a1], g2full[a0:a1], prec[lo:hi]
        den = sum(map(_mul, g_s, pr_s))
        num = sum(map(_mul, g_s, a[lo:hi]))
        var = sum(map(_mul, g2_s, pr_s))
        probs.append(phi_cdf((num / den) / (math.sqrt(var) / den)))
    return probs


def run_one_K(K):
    """Exact expected relative regret of every rule for K cells."""
    _, tau, sigma, p = make_cells(K)
    v_star = optimal_value(tau, p)

    # No sharing: cell k is treated with probability Phi(tau_k / sigma_k).
    r_none = expected_relative_regret(
        [phi_cdf(t / s) for t, s in zip(tau, sigma)], tau, p, v_star)

    # Kernel smoothing across a grid of bandwidths.
    curve = [expected_relative_regret(kernel_treat_probs(tau, sigma, h), tau, p, v_star)
             for h in BANDWIDTHS]

    # Full pooling: precision-weighted mean ~ N(mu, 1 / sum prec); all or none.
    prec = [1.0 / (s * s) for s in sigma]
    total_prec = sum(prec)
    mu = sum(map(_mul, prec, tau)) / total_prec
    q_pool = phi_cdf(mu * math.sqrt(total_prec))
    r_pool = expected_relative_regret([q_pool] * K, tau, p, v_star)

    best_idx = min(range(len(curve)), key=curve.__getitem__)
    return {
        "none": r_none,
        "pool": r_pool,
        "curve": curve,
        "best": curve[best_idx],
        "best_h": BANDWIDTHS[best_idx],
        "max_snr": max(abs(t) / s for t, s in zip(tau, sigma)),
        "v_star": v_star,
    }


def monte_carlo_check(K, h, reps):
    """Simulate `reps` noisy datasets and return (mean, se) regret per rule.

    Uses a direct dense smoother, independent of kernel_treat_probs, so it
    checks the closed-form numbers.
    """
    x, tau, sigma, p = make_cells(K)
    v_star = optimal_value(tau, p)
    prec = [1.0 / (s * s) for s in sigma]
    rows = []
    for xk in x:
        w = [math.exp(-0.5 * ((xk - xj) / h) ** 2) * pj for xj, pj in zip(x, prec)]
        tot = sum(w)
        rows.append([v / tot for v in w])
    value_all = sum(map(_mul, p, tau))
    rng = random.Random(SEED + 7919 * K + 1)
    samples = {"none": [], "kernel": [], "pool": []}
    for _ in range(reps):
        y = [t + s * rng.gauss(0.0, 1.0) for t, s in zip(tau, sigma)]
        v_none = sum(pk * tk for pk, tk, yk in zip(p, tau, y) if yk > 0)
        smoothed = [sum(map(_mul, row, y)) for row in rows]
        v_kern = sum(pk * tk for pk, tk, sk in zip(p, tau, smoothed) if sk > 0)
        v_pool = value_all if sum(map(_mul, prec, y)) > 0 else 0.0
        samples["none"].append((v_star - v_none) / v_star)
        samples["kernel"].append((v_star - v_kern) / v_star)
        samples["pool"].append((v_star - v_pool) / v_star)
    summary = {}
    for name, vals in samples.items():
        m = sum(vals) / reps
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (reps - 1))
        summary[name] = (m, sd / math.sqrt(reps))
    return summary


def loglog_slope(xs, ys):
    """Least-squares slope of log(y) on log(x)."""
    lx = [math.log(v) for v in xs]
    ly = [math.log(v) for v in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den


# ---------------------------------------------------------------------------
# Minimal grayscale PNG drawing (standard library only)
# ---------------------------------------------------------------------------

FONT = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "=": "00000 00000 11111 00000 11111 00000 00000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    "/": "00000 00001 00010 00100 01000 10000 00000",
    "*": "00000 00100 10101 01110 10101 00100 00000",
}
FONT_ROWS = {ch: rows.split() for ch, rows in FONT.items()}


class Canvas:
    """8-bit grayscale raster with just enough drawing for one line chart."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.px = bytearray([255]) * (width * height)

    def rect(self, x0, y0, x1, y1, c):
        """Filled rectangle, inclusive corners, clipped to the canvas."""
        x0, x1 = max(0, x0), min(self.w - 1, x1)
        if x0 > x1:
            return
        for y in range(max(0, y0), min(self.h - 1, y1) + 1):
            base = y * self.w
            self.px[base + x0: base + x1 + 1] = bytes([c]) * (x1 - x0 + 1)

    def polyline(self, pts, c, width=2, dash=None):
        """Polyline; dash = (on, off) in pixels along the path, or None for solid."""
        travelled = 0.0
        half = width // 2
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            n = max(1, int(length * 2))
            for i in range(n + 1):
                t = i / n
                if dash and (travelled + t * length) % (dash[0] + dash[1]) >= dash[0]:
                    continue
                x = int(round(x0 + t * (x1 - x0))) - half
                y = int(round(y0 + t * (y1 - y0))) - half
                self.rect(x, y, x + width - 1, y + width - 1, c)
            travelled += length

    def _shape(self, cx, cy, shape, r, c):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if shape == "o":
                    inside = dx * dx + dy * dy <= r * r
                elif shape == "s":
                    inside = abs(dx) <= r - 1 and abs(dy) <= r - 1
                else:  # upward triangle
                    inside = abs(dx) <= (dy + r) / 2.0
                if inside:
                    self.rect(cx + dx, cy + dy, cx + dx, cy + dy, c)

    def marker(self, cx, cy, shape, c, r=6, hollow=False):
        cx, cy = int(round(cx)), int(round(cy))
        self._shape(cx, cy, shape, r, c)
        if hollow:
            self._shape(cx, cy, shape, r - (3 if shape == "^" else 2), 255)

    @staticmethod
    def text_width(s, scale=2):
        return len(s) * 6 * scale - scale

    def text(self, x, y, s, c=0, scale=2):
        """Horizontal text with (x, y) the top-left corner."""
        for i, ch in enumerate(s.upper()):
            for r, row in enumerate(FONT_ROWS.get(ch, ())):
                for col, bit in enumerate(row):
                    if bit == "1":
                        px = x + (i * 6 + col) * scale
                        py = y + r * scale
                        self.rect(px, py, px + scale - 1, py + scale - 1, c)

    def text_up(self, x, y, s, c=0, scale=2):
        """Text rotated 90 degrees counter-clockwise, (x, y) the bottom-left corner."""
        for i, ch in enumerate(s.upper()):
            for r, row in enumerate(FONT_ROWS.get(ch, ())):
                for col, bit in enumerate(row):
                    if bit == "1":
                        px = x + r * scale
                        py = y - (i * 6 + col) * scale
                        self.rect(px, py - scale + 1, px + scale - 1, py, c)

    def save_png(self, path):
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                        for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                    + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def make_figure(out):
    """Plot relative regret against bandwidth, one line per K, in grayscale."""
    W, H = 900, 600
    L, R, T, B = 100, 870, 80, 510
    cv = Canvas(W, H)
    styles = [("o", None, 0), ("s", (10, 6), 90), ("^", (3, 5), 150)]

    x_none = BANDWIDTHS[0] / 3.0
    x_pool = BANDWIDTHS[-1] * 3.0
    xmin, xmax = BANDWIDTHS[0] / 6.0, BANDWIDTHS[-1] * 6.0

    def X(v):
        return L + math.log(v / xmin) / math.log(xmax / xmin) * (R - L)

    top_val = max(max(r["curve"] + [r["none"], r["pool"]]) for r in out.values()) * 1.08
    step = next(s for s in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0) if top_val / s <= 8)
    n_ticks = int(math.ceil(top_val / step))
    y_top = n_ticks * step

    def Y(v):
        return B - v / y_top * (B - T)

    # Grid, separators, frame.
    for i in range(n_ticks + 1):
        y = int(round(Y(i * step)))
        cv.rect(L, y, R, y, 225)
        label = f"{i * step:.2f}"
        cv.text(L - 8 - cv.text_width(label), y - 7, label)
    ticks = [(x_none, "NONE"), (0.003, "0.003"), (0.03, "0.03"), (0.3, "0.3"),
             (x_pool, "POOL ALL")]
    for v, label in ticks:
        x = int(round(X(v)))
        cv.rect(x, T, x, B, 225)
        cv.rect(x, B, x, B + 5, 0)
        cv.text(x - cv.text_width(label) // 2, B + 10, label)
    for v in (BANDWIDTHS[0] / 1.7, BANDWIDTHS[-1] * 1.7):
        x = int(round(X(v)))
        cv.rect(x, T, x, B, 170)
    cv.rect(L, T, R, T, 0)
    cv.rect(L, B, R, B, 0)
    cv.rect(L, T, L, B, 0)
    cv.rect(R, T, R, B, 0)

    # Curves with filled markers; open markers for no sharing and pool all.
    for (K, res), (shape, dash, col) in zip(out.items(), styles):
        pts = [(X(h), Y(v)) for h, v in zip(BANDWIDTHS, res["curve"])]
        cv.polyline(pts, col, width=2, dash=dash)
        for px, py in pts:
            cv.marker(px, py, shape, col)
        cv.marker(X(x_none), Y(res["none"]), shape, col, r=7, hollow=True)
        cv.marker(X(x_pool), Y(res["pool"]), shape, col, r=7, hollow=True)

    # Legend above the plot.
    lx = L
    for K, (shape, dash, col) in zip(out, styles):
        cv.polyline([(lx, 52), (lx + 36, 52)], col, width=2, dash=dash)
        cv.marker(lx + 18, 52, shape, col)
        label = f"K={K} CELLS"
        cv.text(lx + 46, 45, label)
        lx += 46 + cv.text_width(label) + 40

    title = "TOY SWEEP: REGRET VS AMOUNT OF SMOOTHING (SYNTHETIC DATA)"
    cv.text((W - cv.text_width(title)) // 2, 12, title)
    ylabel = "RELATIVE WELFARE REGRET (V* - V) / V*"
    cv.text_up(14, (T + B) // 2 + cv.text_width(ylabel) // 2, ylabel)
    xlabel = "KERNEL BANDWIDTH H (COVARIATE ON 0 TO 1)"
    cv.text((L + R - cv.text_width(xlabel)) // 2, B + 38, xlabel)
    note = "OPEN MARKERS: NO SHARING (LEFT), POOL ALL (RIGHT)"
    cv.text((L + R - cv.text_width(note)) // 2, B + 64, note, c=90)

    cv.save_png(os.path.join(OUT_DIR, "figure.png"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run the sweep, print a summary, write results.json and figure.png."""
    start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {K: run_one_K(K) for K in K_LIST}

    best = [out[K]["best"] for K in K_LIST]
    slope = loglog_slope(K_LIST, best)
    max_snr = max(out[K]["max_snr"] for K in K_LIST)

    results = {}
    for K in K_LIST:
        results[f"regret_none_K{K}"] = round(out[K]["none"], 4)
        results[f"regret_best_K{K}"] = round(out[K]["best"], 4)
        results[f"best_h_K{K}"] = round(out[K]["best_h"], 4)
    results[f"regret_pool_K{K_LIST[-1]}"] = round(out[K_LIST[-1]]["pool"], 4)
    results["max_cell_snr"] = round(max_snr, 3)
    results["slope_best_vs_K"] = round(slope, 3)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    make_figure(out)

    mc_h = out[MC_CHECK_K]["best_h"]
    mc = monte_carlo_check(MC_CHECK_K, mc_h, REPS)

    print("Toy illustration on synthetic data (bounded per-cell signal-to-noise).")
    print(f"Max per-cell |tau|/sigma: {max_snr:.3f}.")
    print("Exact expected relative welfare regret (V* - V) / V*:")
    print(f"{'K':>6} {'none':>8} {'best kernel':>12} {'best h':>8} {'pool all':>9}")
    for K in K_LIST:
        r = out[K]
        print(f"{K:>6} {r['none']:>8.3f} {r['best']:>12.3f} {r['best_h']:>8.4f} {r['pool']:>9.3f}")
    print(f"Log-log slope of best kernel regret vs K: {slope:.3f}")
    print("Note: best h is chosen with the true effects (oracle inside the toy).")
    exact = {"none": out[MC_CHECK_K]["none"], "kernel": out[MC_CHECK_K]["best"],
             "pool": out[MC_CHECK_K]["pool"]}
    print(f"Monte Carlo check, K = {MC_CHECK_K}, {REPS} simulated datasets "
          f"(kernel at h = {mc_h:.4f}):")
    for name in ("none", "kernel", "pool"):
        m, se = mc[name]
        print(f"  {name:>6}: simulated {m:.3f} (se {se:.3f})   exact {exact[name]:.3f}")
    print(f"Wrote results/results.json and results/figure.png in {time.time() - start:.1f}s.")


if __name__ == "__main__":
    main()
