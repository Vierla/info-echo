"""Animate the reachable states of M_t = zeta * M_{t-1} + x_t for signed writes x_t = +/-1.

Phase 1: build-up at zeta = 0.7 e^{i45deg}, t = 1..11 writes (copies inside copies).
Phase 2: sweep the pole angle psi from 0 to 180 deg at |zeta| = 0.7 with 11 writes.
Colour = two newest signs, as in Figure 14 of the paper.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
R = 0.7
T_MAX = 11
COLORS = {(1, 1): "#2f7fbf", (1, -1): "#4f8f3a", (-1, 1): "#c8691c", (-1, -1): "#8a4fb0"}
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"

# all sign histories; column 0 = newest write
ALL = 1 - 2 * ((np.arange(2**T_MAX)[:, None] >> np.arange(T_MAX)) & 1)


def states(t, psi_deg):
    zeta = R * np.exp(1j * np.deg2rad(psi_deg))
    h = ALL[: 2**t, :t]
    return h @ (zeta ** np.arange(t)), h


def colours(h):
    if h.shape[1] == 1:
        return np.array(["#6b7280"] * len(h))
    return np.array([COLORS[(a, b)] for a, b in zip(h[:, 0], h[:, 1])])


def distinct(m):
    return len(np.unique(np.round(np.c_[m.real, m.imag], 9), axis=0))


# frame schedule: (t, psi)
frames = []
for t in range(1, T_MAX + 1):
    frames += [(t, 45.0)] * (5 if t < T_MAX else 14)
sweep = np.r_[np.linspace(45, 0, 22), [0.0] * 14, np.linspace(0, 180, 80), [180.0] * 8, np.linspace(180, 45, 36)]
frames += [(T_MAX, float(p)) for p in sweep]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig = plt.figure(figsize=(9.6, 5.4), dpi=80, facecolor="white")
ax = fig.add_axes([0.05, 0.09, 0.53, 0.80])
zx = fig.add_axes([0.66, 0.40, 0.30, 0.44])
tx = fig.add_axes([0.62, 0.05, 0.36, 0.30]); tx.axis("off")

lim = 1 / (1 - R) + 0.15
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
ax.set_xlabel(r"Re $M_t$"); ax.set_ylabel(r"Im $M_t$")
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
scat = ax.scatter([], [], s=7, linewidths=0)
title = fig.text(0.05, 0.93, "", fontsize=14, weight="bold")

# z-plane inset
th = np.linspace(0, 2 * np.pi, 300)
zx.plot(np.cos(th), np.sin(th), color=MUTED, lw=1)
zx.plot([0, 1], [0, 0], color="#8fb8dc", lw=5, solid_capstyle="butt", label="RC range")
zx.axhline(0, color=GRID, lw=0.8, zorder=0); zx.axvline(0, color=GRID, lw=0.8, zorder=0)
zx.set_xlim(-1.15, 1.15); zx.set_ylim(-1.15, 1.15); zx.set_aspect("equal")
zx.set_xticks([-1, 0, 1]); zx.set_yticks([-1, 0, 1])
zx.set_title(r"pole $\zeta$ on the $z$-plane", fontsize=11, color=INK)
for s in ("top", "right"):
    zx.spines[s].set_visible(False)
pole, = zx.plot([], [], "o", ms=9, color="#c2410c", mec=INK)
pole_c, = zx.plot([], [], "o", ms=9, color="#c2410c", mec=INK, alpha=0.35)
zx.text(0.5, 0.09, "RC range", ha="center", fontsize=8, color="#4f7fae")

info = tx.text(0.0, 0.95, "", va="top", fontsize=11, family="DejaVu Sans Mono", color=INK)
legend_txt = ("colour = two newest writes\n"
              "  blue ++   green +-\n"
              "  orange -+ purple --")
tx.text(0.0, 0.22, legend_txt, va="top", fontsize=9, color=MUTED, family="DejaVu Sans Mono")


def draw(i):
    t, psi = frames[i]
    m, h = states(t, psi)
    scat.set_offsets(np.c_[m.real, m.imag])
    scat.set_color(colours(h))
    scat.set_sizes(np.full(len(m), 26 if t <= 4 else (12 if t <= 7 else 6)))
    z = R * np.exp(1j * np.deg2rad(psi))
    pole.set_data([z.real], [z.imag]); pole_c.set_data([z.real], [-z.imag])
    n = distinct(m)
    phase = "causal build-up: each state holds a scaled, rotated copy of the last" if i < 5 * (T_MAX - 1) + 14 \
        else "sweeping the pole angle: on the real axis (RC) the copies overlap; an angle unfolds them"
    title.set_text(r"$M_t = \zeta\,M_{t-1} + x_t$,  $x_t=\pm1$" + "   ·   " + phase)
    title.set_fontsize(11.5)
    info.set_text(f"zeta     = 0.7 e^(i{psi:5.1f}°)\n"
                  f"writes t = {t}\n"
                  f"states   = {n:4d} of {2**t}\n"
                  f"bits     = {np.log2(n):.2f} of {t}")
    return scat, pole, pole_c, info, title


# Render every frame, then encode a compact looping GIF with ffmpeg.
# Usage: python make_echo_gif.py assets/information-echo.gif
import os, shutil, subprocess, tempfile
d = tempfile.mkdtemp()
for i in range(len(frames)):
    draw(i); fig.savefig(f"{d}/f{i:04d}.png", facecolor="white")
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "15", "-i", f"{d}/f%04d.png", "-vf",
    "split[a][b];[a]palettegen=max_colors=48:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
    "-loop", "0", OUT], check=True)
shutil.rmtree(d)
print("frames", len(frames))
