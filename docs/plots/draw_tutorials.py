# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
"""Static illustrations and synchronized animations for all four WaveContinuation tutorials."""
import csv
import math
from collections import defaultdict
import numpy as np

from style import docs, hs, plt, save, curve
from anim_helper import fig_to_rgb, save_gif


def read_csv(name):
    with (docs / "data" / f"{name}.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def badge(ax, text, x=0.97, y=0.94, ha="right", va="top", color=hs.INK):
    return ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8.2, color=color,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=hs.PAPER, edgecolor=hs.MIST, lw=0.8),
        zorder=8,
    )


# ---------------------------------------------------------------------------
# Tutorial 1: Crossing folds without losing digits
# ---------------------------------------------------------------------------

def tut_folds_geometry():
    """Parabola predictor-corrector geometry and Moore-Penrose S-curve branch."""
    rows = read_csv("tut_folds_scurve")
    u_s = np.array([float(r["u"]) for r in rows])
    p_s = np.array([float(r["p"]) for r in rows])

    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.25), layout="constrained")
    u_p = np.linspace(-1.15, 1.15, 240)
    a.plot(u_p**2, u_p, color=hs.NAVY, lw=1.45, label=r"Parabola $p=u^2$")
    # Predictor step from (0, 0) along vertical tangent (0, -1)
    h = 0.55
    a.annotate("", xy=(0.0, -h), xytext=(0.0, 0.0),
               arrowprops=dict(arrowstyle="-|>", color=hs.TEAL, lw=1.5), zorder=4)
    a.plot([0.0, 0.95], [-h, -h], color=hs.WINE, ls="--", lw=1.0, label=r"Secant plane $u=-h$")
    a.scatter([0.0], [0.0], s=42, color=hs.WINE, zorder=5, label=r"Fold $(0,0)$, $p''=2$")
    a.scatter([h**2], [-h], s=36, facecolor="white", edgecolor=hs.NAVY, lw=1.4, zorder=6)
    a.annotate(r"$(h^2,-h)$", xy=(h**2, -h), xytext=(0.68, -0.18),
               arrowprops=dict(arrowstyle="->", color=hs.SLATE, lw=0.8), fontsize=8.0, color=hs.NAVY)
    a.set(xlim=(-0.15, 1.25), ylim=(-1.18, 1.18), xlabel="Load  $p$", ylabel="State  $u$")
    a.set_title("(a)  Rounding a quadratic fold", loc="left", fontsize=9.0)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.6, frameon=False)

    u_grid = np.linspace(-1.35, 1.35, 300)
    b.plot(u_grid**3 - u_grid, u_grid, color=hs.MIST, lw=1.8, label=r"Exact $p=u^3-u$")
    b.plot(p_s, u_s, color=hs.NAVY, lw=1.25, marker="o", ms=3.2, mfc="white", label="Moore–Penrose (32 pts)")
    p_fold = 2.0 / (3.0 * math.sqrt(3.0))
    u_fold = 1.0 / math.sqrt(3.0)
    b.scatter([-p_fold, p_fold], [u_fold, -u_fold], s=44, color=hs.WINE, zorder=6, label=r"Folds $\pm 2/(3\sqrt{3})$")
    b.set(xlim=(-1.25, 1.25), ylim=(-1.38, 1.38), xlabel="Load  $p$", ylabel="State  $u$")
    b.set_title("(b)  Adaptive S-curve continuation", loc="left", fontsize=9.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.6, frameon=False)
    save(fig, "tut_folds_geometry",
         "Left panel, pseudo-arclength tangent step and orthogonal correction plane rounding the quadratic fold of p equals u squared. Right panel, adaptive Moore-Penrose continuation rounding both folds of the cubic S-curve.")


def tut_folds_bratu_bem():
    """Float32 bordered solver comparison (BED/BEC/BEM) and Bratu N=32 vs N=64 fold."""
    rows = read_csv("tut_folds_bratu")
    b32 = np.array([(float(r["lambda"]), float(r["umid"])) for r in rows if r["grid"] == "32"])
    b64 = np.array([(float(r["lambda"]), float(r["umid"])) for r in rows if r["grid"] == "64"])

    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.20), layout="constrained")
    methods = ["BED\n(Doolittle)", "BEC\n(Crout)", "BEM\n(Mixed)"]
    state_err = [1.0, 1.0, 1e-8]
    back_err = [0.3333, 0.3333, 9.93e-9]
    x = np.arange(3)
    w = 0.34
    a.bar(x - w/2, state_err, width=w, color=hs.WINE, alpha=0.85, label=r"$|\hat{x}_2 - x_2|$")
    a.bar(x + w/2, back_err, width=w, color=hs.NAVY, alpha=0.85, label="Backward error")
    a.axhline(1e-7, color=hs.SLATE, ls=":", lw=0.9)
    a.set(yscale="log", ylim=(1e-10, 8.0), xticks=x, xticklabels=methods,
          ylabel="Error in Float32")
    a.set_title(r"(a)  Fold pivot $\epsilon=2^{-25}$ (Float32)", loc="left", fontsize=9.0)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=7.6, frameon=False)

    b.plot(b32[:, 0], b32[:, 1], color=hs.WINE, ls="--", lw=1.3, label=r"$N=32$ ($\lambda_c=3.5120$)")
    b.plot(b64[:, 0], b64[:, 1], color=hs.NAVY, lw=1.45, label=r"$N=64$ ($\lambda_c=3.5134$)")
    b.axvline(3.5138307, color=hs.TEAL, ls=":", lw=1.1, label=r"Continuum $3.5138$")
    idx_f = int(np.argmax(b64[:, 0]))
    b.scatter([b64[idx_f, 0]], [b64[idx_f, 1]], s=38, color=hs.WINE, zorder=6)
    b.set(xlim=(-0.1, 3.95), ylim=(-0.1, 4.4), xlabel=r"Bratu load  $\lambda$", ylabel=r"Centre value  $u(1/2)$")
    b.set_title("(b)  Bratu fold and $O(N^{-2})$ limit", loc="left", fontsize=9.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.4, frameon=False)
    save(fig, "tut_folds_bratu_bem",
         "Left panel, Float32 state and backward errors at a near-singular fold pivot showing complete loss of digits in Doolittle and Crout block elimination and machine-precision recovery in mixed elimination BEM. Right panel, Bratu boundary-value fold branch on 32 and 64 intervals converging at second order to Boyd's continuum limit.")


def tut_folds_anim():
    """Animate Moore-Penrose S-curve traversal beside the growing Bratu PDE profile around its fold."""
    s_rows = read_csv("tut_folds_scurve")
    u_s = np.array([float(r["u"]) for r in s_rows])
    p_s = np.array([float(r["p"]) for r in s_rows])
    tu_s = np.array([float(r["tu"]) for r in s_rows])
    tp_s = np.array([float(r["tp"]) for r in s_rows])

    b_rows = read_csv("tut_folds_bratu_profiles")
    x_b = np.linspace(0.0, 1.0, 33)
    lam_b = np.array([float(r["lambda"]) for r in b_rows])
    prof_b = np.array([[float(r[f"u{j}"]) for j in range(33)] for r in b_rows])
    fold_b_idx = int(np.argmax(lam_b))

    n_frames = 40
    s_idxs = np.round(np.linspace(0, len(u_s) - 1, n_frames)).astype(int)
    b_idxs = np.round(np.linspace(0, len(lam_b) - 1, n_frames)).astype(int)
    u_grid = np.linspace(-1.35, 1.35, 240)
    p_fold = 2.0 / (3.0 * math.sqrt(3.0))
    u_fold = 1.0 / math.sqrt(3.0)

    frames = []
    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 2.95), dpi=140, layout="none")
    fig.patch.set_facecolor(hs.PAPER)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.84, bottom=0.18, wspace=0.30)

    for fi in range(n_frames):
        si = s_idxs[fi]
        bi = b_idxs[fi]
        a.cla(); b.cla()
        a.set_facecolor(hs.PAPER); b.set_facecolor(hs.PAPER)

        a.plot(u_grid**3 - u_grid, u_grid, color=hs.MIST, lw=1.6)
        a.plot(p_s[:si + 1], u_s[:si + 1], color=hs.NAVY, lw=1.55)
        a.scatter([p_s[si]], [u_s[si]], s=44, color=hs.NAVY, zorder=6)
        # Draw current unit tangent vector
        a.annotate("", xy=(p_s[si] + 0.32 * tp_s[si], u_s[si] + 0.32 * tu_s[si]),
                   xytext=(p_s[si], u_s[si]),
                   arrowprops=dict(arrowstyle="-|>", color=hs.TEAL, lw=1.5), zorder=5)
        if u_s[si] <= u_fold:
            a.scatter([-p_fold], [u_fold], s=42, color=hs.WINE, zorder=7)
        if u_s[si] <= -u_fold:
            a.scatter([p_fold], [-u_fold], s=42, color=hs.WINE, zorder=7)
        a.set(xlim=(-1.25, 1.25), ylim=(-1.38, 1.38), xlabel="Load  $p$", ylabel="State  $u$")
        a.set_title("(a)  S-curve Moore–Penrose march", loc="left", fontsize=9.0)
        badge(a, f"pt {si+1}/{len(u_s)}", x=0.04, y=0.95, ha="left", va="top")

        col_b = hs.WINE if bi > fold_b_idx else hs.NAVY
        arm = "upper arm" if bi > fold_b_idx else "lower arm"
        b.plot(x_b, prof_b[fold_b_idx], color=hs.SLATE, ls=":", lw=1.0, label=r"Fold $\lambda_c=3.512$")
        b.plot(x_b, prof_b[bi], color=col_b, lw=1.7)
        b.fill_between(x_b, 0.0, prof_b[bi], color=col_b, alpha=0.10)
        b.set(xlim=(0.0, 1.0), ylim=(0.0, 4.4), xlabel="Interval  $x$", ylabel="Bratu profile  $u(x)$")
        b.set_title("(b)  Bratu PDE crossing its fold", loc="left", fontsize=9.0)
        badge(b, f"$\\lambda={lam_b[bi]:.3f}$ ({arm})", x=0.96, y=0.94, color=col_b)
        frames.append(fig_to_rgb(fig))
    plt.close(fig)
    save_gif(frames, docs / "figures" / "tut_folds_anim.gif", fps=14, end_hold_ms=650, max_colors=56, dither=False)

    # Synchronized 4-panel static snapshot SVG
    snap_b = [4, fold_b_idx, min(fold_b_idx + 10, len(lam_b) - 1), len(lam_b) - 1]
    fig, axes = plt.subplots(1, 4, figsize=(hs.WIDTH, 2.30), layout="constrained", sharey=True)
    for j, (ax, bi) in enumerate(zip(axes, snap_b)):
        col_b = hs.WINE if bi > fold_b_idx else hs.NAVY
        ax.plot(x_b, prof_b[fold_b_idx], color=hs.SLATE, ls=":", lw=0.9, label="Fold profile")
        ax.plot(x_b, prof_b[bi], color=col_b, lw=1.35, label="Current $u(x)$")
        ax.fill_between(x_b, 0.0, prof_b[bi], color=col_b, alpha=0.10)
        ax.set(xlim=(0.0, 1.0), ylim=(0.0, 4.4), xticks=[0, 0.5, 1], xlabel="$x$")
        arm = "upper" if bi > fold_b_idx else ("fold" if bi == fold_b_idx else "lower")
        ax.set_title(f"$\\lambda={lam_b[bi]:.2f}$ ({arm})\n$u(1/2)={prof_b[bi,16]:.2f}$", loc="left", fontsize=7.9)
        if j == 0:
            ax.set_ylabel("Bratu  $u(x)$")
    save(fig, "tut_folds_anim",
         "Four stages of the Bratu profile u(x) crossing the critical fold at lambda equal to 3.512 from the lower arm onto the upper unstable arm, synchronized with the animated Moore-Penrose S-curve traversal.")


# ---------------------------------------------------------------------------
# Tutorial 2: High-order asymptotic arcs and vector Pade
# ---------------------------------------------------------------------------

def tut_anm_pade_pole():
    """Degree-5 Taylor breakdown vs exact Pade recovery near pole a=1, and Vannucci indicator."""
    a_g = np.linspace(0.0, 0.94, 220)
    exact = a_g / (1.0 - a_g)
    taylor5 = sum(a_g**k for k in range(1, 6))

    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.25), layout="constrained")
    a.plot(a_g, exact, color=hs.NAVY, lw=1.6, label=r"Exact & vector Padé $a/(1-a)$")
    a.plot(a_g, taylor5, color=hs.WINE, ls="--", lw=1.4, label="Degree-5 Taylor")
    a.axvline(1.0, color=hs.OCHRE, ls=":", lw=1.2, label="Detected pole $a=1$")
    a.scatter([0.9, 0.9], [9.0, sum(0.9**k for k in range(1, 6))], s=34, color=[hs.NAVY, hs.WINE], zorder=6)
    a.annotate("9.00 vs 3.69", xy=(0.86, 9.0), xytext=(0.14, 9.0),
               arrowprops=dict(arrowstyle="->", color=hs.SLATE, lw=0.8), fontsize=8.0, color=hs.INK, va="center")
    a.set(xlim=(0.0, 1.06), ylim=(0.0, 12.2), xlabel="Arc coordinate  $a$", ylabel="First component  $u_1(a)$")
    a.set_title("(a)  Vector Padé vs. Taylor near pole", loc="left", fontsize=9.0)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.6, frameon=False)

    # Panel (b): Vannucci fold indicator mu(a) = u(a) / u_0 on parabola from u0 = 0.1
    u_curve = np.linspace(0.1, -0.05, 160)
    p_curve = u_curve**2
    a_v = (-(u_curve - 0.1) - 0.2 * (p_curve - 0.01)) / math.sqrt(1.04)
    mu_exact = u_curve / 0.1
    mu_wrong = np.ones_like(a_v)
    b.axhline(0.0, color=hs.SLATE, ls=":", lw=0.9)
    b.plot(a_v, mu_exact, color=hs.NAVY, lw=1.55, label=r"Corrected $\mu(a)=u(a)/u_0$")
    b.plot(a_v, mu_wrong, color=hs.WINE, ls="--", lw=1.3, label="Uncorrected Eq. (31)")
    a_star = (0.1 + 0.002) / math.sqrt(1.04)
    b.scatter([a_star], [0.0], s=42, color=hs.TEAL, zorder=6, label=rf"Fold zero $a^*={a_star:.4f}$")
    b.set(xlim=(0.0, 0.15), ylim=(-0.55, 1.35), xlabel="Arc coordinate  $a$", ylabel=r"Fold indicator  $\mu(a)$")
    b.set_title("(b)  Corrected Vannucci fold test", loc="left", fontsize=9.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.6, frameon=False)
    save(fig, "tut_anm_pade_pole",
         "Left panel, degree-5 Taylor truncation breaking down near the real pole at a equal to 1 while the common-denominator vector Pade approximant reproduces a over 1 minus a exactly. Right panel, corrected Vannucci fold indicator crossing zero cleanly at the parabola fold, contrasted with the zero-slope error of the uncorrected formula.")


def tut_anm_bratu_jet():
    """14 native-AD ANM arcs across Bratu fold and Taylor coefficient decay."""
    rows = read_csv("tut_anm_bratu")
    by_arc = defaultdict(list)
    for r in rows:
        by_arc[int(r["arc"])].append((float(r["lambda"]), float(r["umid"])))

    crows = read_csv("tut_anm_bratu_coeffs")
    ords = np.array([int(r["order"]) for r in crows])
    c1 = np.array([float(r["arc1"]) for r in crows])
    c6 = np.array([float(r["arc6"]) for r in crows])
    c10 = np.array([float(r["arc10"]) for r in crows])

    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.25), layout="constrained")
    for k, pts in sorted(by_arc.items()):
        arr = np.array(pts)
        col = hs.NAVY if k % 2 == 1 else hs.TEAL
        a.plot(arr[:, 0], arr[:, 1], color=col, lw=1.6)
        a.scatter([arr[0, 0]], [arr[0, 1]], s=24, facecolor="white", edgecolor=hs.WINE, lw=1.1, zorder=5)
    a.scatter([3.512045], [1.1865], s=42, color=hs.WINE, zorder=6, label=r"Fold $\lambda_c=3.5120$")
    a.plot([], [], color=hs.NAVY, lw=1.6, label="Odd ANM arcs (14 total)")
    a.plot([], [], color=hs.TEAL, lw=1.6, label="Even ANM arcs")
    a.set(xlim=(-0.1, 3.85), ylim=(-0.1, 4.3), xlabel=r"Bratu load  $\lambda$", ylabel=r"Centre value  $u(1/2)$")
    a.set_title("(a)  Native-jet ANM on $u''+\\lambda e^u=0$", loc="left", fontsize=9.0)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.5, frameon=False)

    curve(b, 0, ords, c1, "Arc 1 (start)", 2)
    curve(b, 2, ords, c6, "Arc 6 (near fold)", 2)
    curve(b, 1, ords, c10, "Arc 10 (upper arm)", 2)
    b.set(yscale="log", xlim=(0, 16), ylim=(1e-12, 20.0), xlabel="Taylor order  $k$",
          ylabel=r"Coefficient norm  $\|u_k\|_2$", xticks=[0, 4, 8, 12, 16])
    b.set_title("(b)  Cauchy-product jet decay", loc="left", fontsize=9.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.5, frameon=False)
    save(fig, "tut_anm_bratu_jet",
         "Left panel, fourteen continuous order-16 asymptotic numerical arcs traversing the non-polynomial exponential Bratu fold without manual quadratic recasting. Right panel, decay of native Cauchy-product Taylor coefficient norms across three arcs.")


def tut_anm_anim():
    """Animate ANM (16 arcs, 32 facts) racing fixed-cap PALC (103 steps, 329 facts) on the S-curve."""
    rows = read_csv("tut_anm_race")
    anm_pts = [(int(r["arc_or_step"]), float(r["u"]), float(r["p"]), int(r["cum_facts"])) for r in rows if r["method"] == "anm"]
    palc_pts = [(int(r["arc_or_step"]), float(r["u"]), float(r["p"]), int(r["cum_facts"])) for r in rows if r["method"] == "palc"]

    anm_u = np.array([x[1] for x in anm_pts])
    anm_p = np.array([x[2] for x in anm_pts])
    anm_arc = np.array([x[0] for x in anm_pts])
    anm_f = np.array([x[3] for x in anm_pts])

    palc_u = np.array([x[1] for x in palc_pts])
    palc_p = np.array([x[2] for x in palc_pts])
    palc_f = np.array([x[3] for x in palc_pts])

    u_grid = np.linspace(-1.35, 1.35, 240)
    n_frames = 42
    # Sweep progress fraction from 0 to 1 across the branch
    frames = []
    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 2.95), dpi=140, layout="none")
    fig.patch.set_facecolor(hs.PAPER)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.84, bottom=0.18, wspace=0.30)

    for fi in range(n_frames):
        frac = fi / (n_frames - 1)
        ai = max(1, int(round(frac * (len(anm_u) - 1))))
        pi = max(1, int(round(frac * (len(palc_u) - 1))))
        a.cla(); b.cla()
        a.set_facecolor(hs.PAPER); b.set_facecolor(hs.PAPER)

        a.plot(u_grid**3 - u_grid, u_grid, color=hs.MIST, lw=1.6)
        a.plot(anm_p[:ai + 1], anm_u[:ai + 1], color=hs.NAVY, lw=1.8)
        # Mark completed arc junctions
        junc = np.where(np.diff(anm_arc[:ai + 1]) > 0)[0]
        if len(junc):
            a.scatter(anm_p[junc], anm_u[junc], s=26, facecolor="white", edgecolor=hs.TEAL, lw=1.2, zorder=5)
        a.scatter([anm_p[ai]], [anm_u[ai]], s=44, color=hs.NAVY, zorder=6)
        a.set(xlim=(-1.25, 1.25), ylim=(-1.38, 1.38), xlabel="Load  $p$", ylabel="State  $u$")
        a.set_title("(a)  ANM order 20 (long arcs)", loc="left", fontsize=9.0)
        badge(a, f"arc {anm_arc[ai]}/16\n{anm_f[ai]} facts", x=0.04, y=0.95, ha="left", va="top", color=hs.NAVY)

        b.plot(u_grid**3 - u_grid, u_grid, color=hs.MIST, lw=1.6)
        b.plot(palc_p[:pi + 1], palc_u[:pi + 1], color=hs.WINE, lw=1.4)
        b.scatter(palc_p[:pi + 1:2], palc_u[:pi + 1:2], s=14, facecolor="white", edgecolor=hs.WINE, lw=0.8, zorder=4)
        b.scatter([palc_p[pi]], [palc_u[pi]], s=42, color=hs.WINE, zorder=6)
        b.set(xlim=(-1.25, 1.25), ylim=(-1.38, 1.38), xlabel="Load  $p$", ylabel="State  $u$")
        b.set_title("(b)  Fixed-cap PALC (short steps)", loc="left", fontsize=9.0)
        badge(b, f"step {pi}/{len(palc_u)-1}\n{palc_f[pi]} facts", x=0.04, y=0.95, ha="left", va="top", color=hs.WINE)
        frames.append(fig_to_rgb(fig))
    plt.close(fig)
    save_gif(frames, docs / "figures" / "tut_anm_anim.gif", fps=14, end_hold_ms=650, max_colors=56, dither=False)

    # Synchronized 4-panel static snapshot SVG comparing cumulative factorizations along progress
    snap_fracs = [0.25, 0.50, 0.75, 1.0]
    fig, axes = plt.subplots(1, 4, figsize=(hs.WIDTH, 2.35), layout="constrained", sharey=True)
    for j, (ax, frac) in enumerate(zip(axes, snap_fracs)):
        ai = int(round(frac * (len(anm_u) - 1)))
        pi = int(round(frac * (len(palc_u) - 1)))
        ax.plot(u_grid**3 - u_grid, u_grid, color=hs.MIST, lw=1.3)
        ax.plot(anm_p[:ai + 1], anm_u[:ai + 1], color=hs.NAVY, lw=1.45, label="ANM arcs")
        junc = np.where(np.diff(anm_arc[:ai + 1]) > 0)[0]
        if len(junc):
            ax.scatter(anm_p[junc], anm_u[junc], s=18, facecolor="white", edgecolor=hs.TEAL, lw=1.0, zorder=5)
        ax.set(xlim=(-1.25, 1.25), ylim=(-1.38, 1.38), xticks=[-1, 0, 1], xlabel="$p$")
        ax.set_title(f"ANM: {anm_f[ai]} facts\nPALC: {palc_f[pi]} facts", loc="left", fontsize=7.9)
        if j == 0:
            ax.set_ylabel("State  $u$")
    save(fig, "tut_anm_anim",
         "Four stages along the cubic S-curve comparing cumulative matrix factorizations of order-20 asymptotic numerical arcs against fixed-step pseudo-arclength continuation (16 arcs and 32 factorizations versus 103 steps and 329 factorizations).")


# ---------------------------------------------------------------------------
# Tutorial 3: Switching branches and discovering isolas
# ---------------------------------------------------------------------------

def tut_branching_transcritical():
    """Transcritical crossing with algebraic tangents vs isolated zero rejection."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.25), layout="constrained")
    p_g = np.linspace(-1.25, 1.25, 100)
    a.plot(p_g, np.zeros_like(p_g), color=hs.SLATE, lw=1.5, label="Primary $u=0$")
    a.plot(p_g[p_g >= 0], p_g[p_g >= 0], color=hs.NAVY, lw=1.65, label="Switched arm $+u=p$")
    a.plot(p_g[p_g <= 0], p_g[p_g <= 0], color=hs.WINE, ls="--", lw=1.65, label="Switched arm $-u=p$")
    a.annotate("", xy=(0.0, 0.55), xytext=(0.0, 0.0),
               arrowprops=dict(arrowstyle="-|>", color=hs.OCHRE, lw=1.3), zorder=4)
    a.annotate("Perp. fails", xy=(0.0, 0.50), xytext=(-1.12, 0.78),
               arrowprops=dict(arrowstyle="->", color=hs.OCHRE, lw=0.9), fontsize=7.6, color=hs.OCHRE)
    a.scatter([0.0], [0.0], s=44, color=hs.TEAL, zorder=6, label=r"Simple BP ($\Delta=+1$)")
    a.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), xlabel="Parameter  $p$", ylabel="State  $u$")
    a.set_title("(a)  Transcritical crossing $u(u-p)=0$", loc="left", fontsize=9.0)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=7.1, frameon=False, columnspacing=0.6)

    pp, uu = np.meshgrid(np.linspace(-1.0, 1.0, 120), np.linspace(-1.0, 1.0, 120))
    zz = uu**2 + pp**2
    b.contour(pp, uu, zz, levels=[0.1, 0.3, 0.6, 1.0], colors=[hs.MIST, hs.SLATE, hs.TEAL, hs.NAVY], linewidths=1.05)
    b.scatter([0.0], [0.0], s=50, marker="x", color=hs.WINE, lw=2.0, zorder=6, label=r"Isolated zero ($\Delta=-4$)")
    b.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.08), xlabel="Parameter  $p$", ylabel="State  $u$")
    b.set_title("(b)  Isolated zero $u^2+p^2=0$", loc="left", fontsize=9.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.5, frameon=False)
    save(fig, "tut_branching_transcritical",
         "Left panel, transcritical crossing showing the primary line, both algebraically switched arms of u equals p, and why a purely perpendicular predictor misses the branch. Right panel, level contours of u squared plus p squared showing the isolated zero with negative projected-Hessian discriminant where branch switching is refused.")


def tut_branching_deflation():
    """Deflated residual barrier at p=1 and discovered root count across p."""
    u = np.linspace(-0.2, 2.9, 500)
    F = (u - 0.1) * ((u - 2.0)**2 - 0.25)
    # Deflated operator M(u; 0.1) = (1 / |u - 0.1|^2 + 1) * F(u)
    dist2 = np.maximum((u - 0.1)**2, 1e-4)
    F_def = (1.0 / dist2 + 1.0) * F

    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.25), layout="constrained")
    a.axhline(0.0, color=hs.SLATE, ls=":", lw=0.9)
    a.plot(u, F, color=hs.NAVY, lw=1.45, label=r"Original $F(u,1)$")
    mask = np.abs(u - 0.1) > 0.08
    a.plot(u[mask], np.clip(F_def[mask], -9.0, 9.0), color=hs.WINE, ls="--", lw=1.35, label=r"Deflated $M(u;0.1)F$")
    a.axvline(0.1, color=hs.OCHRE, ls=":", lw=1.1)
    a.scatter([0.1], [0.0], s=36, facecolor="white", edgecolor=hs.OCHRE, lw=1.4, zorder=6)
    a.scatter([1.5, 2.5], [0.0, 0.0], s=42, color=hs.TEAL, zorder=6, label="Discovered isola roots")
    a.set(xlim=(-0.2, 2.9), ylim=(-6.5, 6.5), xlabel="State  $u$  at $p=1$", ylabel="Residual")
    a.set_title("(a)  Pole barrier removes $u_1=0.1$", loc="left", fontsize=9.0)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.5, frameon=False)

    ps = [0.0, 0.4, 0.8, 1.0, 1.2, 1.6]
    counts_def = [1, 1, 3, 3, 3, 1]
    counts_palc = [1, 1, 1, 1, 1, 1]
    x = np.arange(len(ps))
    w = 0.36
    b.bar(x - w/2, counts_palc, width=w, color=hs.SLATE, alpha=0.65, label="Plain PALC")
    b.bar(x + w/2, counts_def, width=w, color=hs.NAVY, alpha=0.90, label="Deflated continuation")
    b.set(xticks=x, xticklabels=[f"{p:.1f}" for p in ps], ylim=(0, 3.6), yticks=[0, 1, 2, 3],
          xlabel="Continuation parameter  $p$", ylabel="Solutions found")
    b.set_title("(b)  Root count across the isola window", loc="left", fontsize=9.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.5, frameon=False)
    save(fig, "tut_branching_deflation",
         "Left panel, original and deflated residuals at p equal to 1 illustrating how the shifted rank-one deflation pole repels Newton from the primary root u equal to 0.1 toward the detached isola roots at 1.5 and 2.5. Right panel, number of coexisting roots detected by plain continuation versus deflated continuation across parameter p.")


def tut_branching_anim():
    """Animate two-pass deflated discovery followed by PALC loop closure around the detached isola."""
    rows = read_csv("tut_branching_isola")
    def_pts = [(int(r["idx"]), float(r["p"]), float(r["u"])) for r in rows if r["section"] == "deflated"]
    loop_pts = [(float(r["p"]), float(r["u"])) for r in rows if r["section"] == "loop"]
    lp_p = np.array([x[0] for x in loop_pts])
    lp_u = np.array([x[1] for x in loop_pts])
    ps = [0.0, 0.4, 0.8, 1.0, 1.2, 1.6]
    th = np.linspace(0, 2 * np.pi, 180)
    p_circ = 1.0 + 0.5 * np.cos(th)
    u_circ = 2.0 + 0.5 * np.sin(th)
    p_line = np.linspace(-0.05, 1.65, 60)

    # Phase 1 (18 frames): deflated parameter sweep p = 0 -> 1.6; Phase 2 (26 frames): PALC traces loop
    n_p1, n_p2 = 18, 26
    frames = []
    fig, ax = plt.subplots(figsize=(hs.WIDTH, 3.0), dpi=140, layout="none")
    fig.patch.set_facecolor(hs.PAPER)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.84, bottom=0.17)

    for fi in range(n_p1 + n_p2):
        ax.cla()
        ax.set_facecolor(hs.PAPER)
        # Subtle exact manifold guide
        ax.plot(p_line, 0.1 * p_line, color=hs.MIST, lw=1.6, label="Primary line $u=0.1p$")
        ax.plot(p_circ, u_circ, color=hs.MIST, ls=":", lw=1.4, label="Detached isola")

        if fi < n_p1:
            stage = min(len(ps), 1 + int(fi * len(ps) / n_p1))
            p_cur = ps[stage - 1]
            ax.axvline(p_cur, color=hs.OCHRE, ls="--", lw=1.0)
            ax.plot(p_line[p_line <= p_cur + 1e-9], 0.1 * p_line[p_line <= p_cur + 1e-9], color=hs.SLATE, lw=1.8)
            seen = [(p, u) for idx, p, u in def_pts if idx <= stage]
            ax.scatter([x[0] for x in seen], [x[1] for x in seen], s=42, marker="D",
                       facecolor="white", edgecolor=hs.WINE, lw=1.4, zorder=6, label="Deflated discoveries")
            badge(ax, f"Pass 1: deflated sweep  $p={p_cur:.1f}$", x=0.97, y=0.33, ha="right", va="center", color=hs.WINE)
        else:
            k = min(len(lp_p) - 1, int(round((fi - n_p1) * (len(lp_p) - 1) / (n_p2 - 1))))
            ax.plot(p_line, 0.1 * p_line, color=hs.SLATE, lw=1.6)
            ax.scatter([x[1] for x in def_pts], [x[2] for x in def_pts], s=32, marker="D",
                       facecolor="white", edgecolor=hs.WINE, lw=1.1, zorder=5, label="Deflated discoveries")
            ax.plot(lp_p[:k + 1], lp_u[:k + 1], color=hs.NAVY, lw=2.0, label="PALC closed loop", zorder=6)
            ax.scatter([lp_p[k]], [lp_u[k]], s=46, color=hs.NAVY, zorder=7)
            if np.min(lp_p[:k + 1]) <= 0.52:
                ax.scatter([0.5], [2.0], s=40, color=hs.TEAL, zorder=8)
            if np.max(lp_p[:k + 1]) >= 1.48:
                ax.scatter([1.5], [2.0], s=40, color=hs.TEAL, zorder=8)
            badge(ax, f"Pass 2: PALC loop  $(p,u)=({lp_p[k]:.2f},{lp_u[k]:.2f})$", x=0.97, y=0.33, ha="right", va="center", color=hs.NAVY)

        ax.set(xlim=(-0.1, 1.72), ylim=(-0.15, 2.82), xlabel="Parameter  $p$", ylabel="State  $u$")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False, fontsize=7.6, columnspacing=0.9)
        frames.append(fig_to_rgb(fig))
    plt.close(fig)
    save_gif(frames, docs / "figures" / "tut_branching_anim.gif", fps=13, end_hold_ms=700, max_colors=56, dither=False)

    # Synchronized 4-panel static snapshot SVG
    fig, axes = plt.subplots(1, 4, figsize=(hs.WIDTH, 2.35), layout="constrained", sharey=True)
    stages_snap = [("Deflation $p=0.4$", 2, 0), ("Isola found $p=1.0$", 4, 0),
                   ("PALC half-loop", 6, len(lp_p)//2), ("Closed loop", 6, len(lp_p)-1)]
    for j, (ax, (lbl, st, lk)) in enumerate(zip(axes, stages_snap)):
        ax.plot(p_line, 0.1 * p_line, color=hs.SLATE, lw=1.2)
        ax.plot(p_circ, u_circ, color=hs.MIST, ls=":", lw=1.1)
        seen = [(p, u) for idx, p, u in def_pts if idx <= st]
        ax.scatter([x[0] for x in seen], [x[1] for x in seen], s=22, marker="D",
                   facecolor="white", edgecolor=hs.WINE, lw=1.0, zorder=5)
        if lk > 0:
            ax.plot(lp_p[:lk + 1], lp_u[:lk + 1], color=hs.NAVY, lw=1.5, zorder=6)
        ax.set(xlim=(-0.08, 1.72), ylim=(-0.15, 2.75), xticks=[0, 0.8, 1.6], xlabel="$p$")
        ax.set_title(lbl, loc="left", fontsize=8.0)
        if j == 0:
            ax.set_ylabel("State  $u$")
    save(fig, "tut_branching_anim",
         "Four stages of global bifurcation discovery: deflated continuation locates the detached circular isola roots away from the primary line u equal to 0.1 p, and pseudo-arclength continuation then closes the full loop between folds at p equal to 0.5 and 1.5.")


# ---------------------------------------------------------------------------
# Tutorial 4: Freezing symmetries and verifying nonlinear water waves
# ---------------------------------------------------------------------------

def tut_waves_whitham():
    """Whitham B=0 three distinct turning points (c, V2, c_tilde) and symmetry freezing."""
    rows = read_csv("tut_waves_whitham")
    H = np.array([float(r["H"]) for r in rows])
    c = np.array([float(r["c"]) for r in rows])
    V2 = np.array([float(r["V2"]) for r in rows])
    ct = np.array([float(r["c_tilde"]) for r in rows])

    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.20), layout="constrained")
    a.plot(H, c, color=hs.NAVY, lw=1.5, label=r"$B=0$ speed $c$")
    a.plot(H, ct, color=hs.WINE, ls="--", lw=1.45, label=r"Zero-mean $\tilde{c}=c-\frac{3}{2}w_0$")
    ic = int(np.argmin(c))
    ict = int(np.argmax(ct))
    a.scatter([H[ic]], [c[ic]], s=40, color=hs.NAVY, zorder=6)
    a.scatter([H[ict]], [ct[ict]], s=40, color=hs.WINE, zorder=6)
    a.axvline(H[ic], color=hs.NAVY, ls=":", lw=0.85)
    a.axvline(H[ict], color=hs.WINE, ls=":", lw=0.85)
    a.set(xlim=(0.25, 0.74), ylim=(0.74, 0.99), xlabel="Wave height  $H$", ylabel="Wave speed")
    a.set_title("(a)  Two speed conventions turn apart", loc="left", fontsize=9.0)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.5, frameon=False)

    iv = int(np.argmax(V2))
    b.plot(H, V2, color=hs.TEAL, lw=1.55, label=r"$V_2=\frac{1}{\pi}\int_{-\pi}^{\pi}\varphi^2\,\mathrm{d}x$")
    b.scatter([H[iv]], [V2[iv]], s=42, color=hs.TEAL, zorder=6, label=rf"Max $V_2$ ($H={H[iv]:.3f}$)")
    for hx, col in [(H[ic], hs.NAVY), (H[iv], hs.TEAL), (H[ict], hs.WINE)]:
        b.axvline(hx, color=col, ls=":", lw=0.9)
    b.annotate(r"$c_{\min}$", xy=(H[ic], 0.032), xytext=(0.40, 0.024),
               arrowprops=dict(arrowstyle="->", color=hs.NAVY, lw=0.8), fontsize=7.6, color=hs.NAVY)
    b.annotate(r"$\tilde{c}_{\max}$", xy=(H[ict], 0.048), xytext=(0.55, 0.048),
               arrowprops=dict(arrowstyle="->", color=hs.WINE, lw=0.8), fontsize=7.6, color=hs.WINE, va="center")
    b.set(xlim=(0.25, 0.76), ylim=(0.015, 0.098), xlabel="Wave height  $H$", ylabel=r"Squared norm  $V_2$")
    b.set_title("(b)  Exact ordering of three turns", loc="left", fontsize=9.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, fontsize=7.5, frameon=False)
    save(fig, "tut_waves_whitham",
         "Left panel, Whitham periodic wave speed under the zero-Bernoulli convention versus the zero-mean frame showing distinct turning heights. Right panel, squared norm V2 confirming the strict ordering of the three turns: speed minimum, norm maximum, and zero-mean speed maximum.")


def tut_waves_bernoulli():
    """Final Stokes wave (H/L = 0.095) Bernoulli constancy and 56-mode spectral decay."""
    rows = read_csv("tut_waves_stokes_check")
    b_alpha = np.array([float(r["x"]) for r in rows if r["section"] == "bernoulli"])
    b_val = np.array([float(r["val"]) for r in rows if r["section"] == "bernoulli"])
    s_m = np.array([int(float(r["x"])) for r in rows if r["section"] == "spectrum"])
    s_val = np.array([float(r["val"]) for r in rows if r["section"] == "spectrum"])

    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.15), layout="constrained")
    a.axhline(0.0, color=hs.SLATE, ls=":", lw=0.8)
    a.plot(b_alpha, 1e9 * b_val, color=hs.NAVY, lw=1.35)
    a.set(xlim=(0.0, np.pi), xlabel=r"Conformal coordinate  $\alpha$",
          ylabel=r"$(B(\alpha)-\bar{B})\times 10^9$",
          xticks=[0, np.pi/2, np.pi], xticklabels=["0", r"$\pi/2$", r"$\pi$"])
    a.set_title(r"(a)  Bernoulli spread ($1.13\times 10^{-8}$)", loc="left", fontsize=9.0)

    b.semilogy(s_m, s_val, color=hs.NAVY, lw=1.45, marker="o", ms=3.0, markevery=4, mfc="white", label=r"$|w_m|$ ($M=56$)")
    b.axhline(s_val[-1], color=hs.WINE, ls=":", lw=0.95, label=r"$|w_{56}|=5.7\times 10^{-11}$")
    b.set(xlim=(0, 56), ylim=(1e-12, 1.0), xlabel="Fourier cosine mode  $m$",
          ylabel=r"Mode amplitude  $|w_m|$", xticks=[0, 14, 28, 42, 56])
    b.set_title("(b)  Exponential spectral resolution", loc="left", fontsize=9.0)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=7.4, frameon=False, columnspacing=0.7)
    save(fig, "tut_waves_bernoulli",
         "Independent physical checks of the final Babenko-Stokes wave at steepness H over L equal to 0.095: Bernoulli head variation across collocation nodes stays within 1.13 times 10 to the minus 8, and the 56-mode cosine spectrum decays exponentially to 5.7 times 10 to the minus 11.")


def tut_waves_anim():
    """Animate propagating Babenko-Stokes wave sharpening from linear to H/L = 0.095 along its branch."""
    b_rows = read_csv("tut_waves_stokes_branch")
    br_idx = np.array([int(r["idx"]) for r in b_rows])
    br_s = np.array([float(r["steepness"]) for r in b_rows])
    br_c = np.array([float(r["c"]) for r in b_rows])

    p_rows = read_csv("tut_waves_stokes_profiles")
    profs = defaultdict(list)
    for r in p_rows:
        profs[int(r["idx"])].append((float(r["x"]), float(r["y"])))
    for k in profs:
        profs[k] = np.array(profs[k])

    # 44 frames: climb branch indices smoothly while propagating the periodic wave rightward by 2 wavelengths
    n_frames = 44
    idxs = np.round(np.linspace(0, len(br_idx) - 1, n_frames)).astype(int)
    frames = []
    fig, (a, b) = plt.subplots(1, 2, figsize=(hs.WIDTH, 2.95), dpi=140, layout="none",
                               gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(hs.PAPER)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.84, bottom=0.18, wspace=0.32)

    for fi, bi in enumerate(idxs):
        k_id = int(br_idx[bi])
        xy = profs[k_id]
        # Tile periodically across 2 wavelengths and shift rightward smoothly to show wave propagation
        shift = 2.0 * np.pi * (fi / n_frames) * 1.5
        xs_all = np.concatenate([xy[:, 0] - 2*np.pi, xy[:, 0], xy[:, 0] + 2*np.pi, xy[:, 0] + 4*np.pi]) + shift
        ys_all = np.concatenate([xy[:, 1], xy[:, 1], xy[:, 1], xy[:, 1]])
        # Wrap into [-pi, pi] cleanly
        mask = (xs_all >= -np.pi - 0.1) & (xs_all <= np.pi + 0.1)
        x_w = xs_all[mask]
        y_w = ys_all[mask]
        order = np.argsort(x_w)
        x_w, y_w = x_w[order], y_w[order]

        s_cur, c_cur = br_s[bi], br_c[bi]
        a.cla(); b.cla()
        a.set_facecolor(hs.PAPER); b.set_facecolor(hs.PAPER)
        a.fill_between(x_w, -0.42, y_w, color=hs.TEAL, alpha=0.12)
        a.axhline(0.0, color=hs.SLATE, ls=":", lw=0.8)
        a.plot(x_w, y_w, color=hs.NAVY, lw=1.65)
        a.set(xlim=(-np.pi, np.pi), ylim=(-0.38, 0.48), xlabel="Physical position  $kx$",
              ylabel="Elevation  $ky$", xticks=[-np.pi, 0, np.pi], xticklabels=[r"$-\pi$", "0", r"$\pi$"])
        a.set_title("(a)  Propagating Babenko–Stokes wave", loc="left", fontsize=9.0)
        badge(a, f"$H/L={s_cur:.3f}$  |  $c={c_cur:.4f}$", x=0.97, y=0.95)

        b.plot(br_s, br_c, color=hs.MIST, lw=1.6)
        b.plot(br_s[:bi + 1], br_c[:bi + 1], color=hs.NAVY, lw=1.7)
        b.scatter([s_cur], [c_cur], s=44, color=hs.WINE, zorder=6)
        b.set(xlim=(0.01, 0.102), ylim=(0.998, 1.052), xlabel="Steepness  $H/L$", ylabel="Phase speed  $c$")
        b.set_title("(b)  Continuation branch", loc="left", fontsize=9.0)
        frames.append(fig_to_rgb(fig))
    plt.close(fig)
    save_gif(frames, docs / "figures" / "tut_waves_anim.gif", fps=15, end_hold_ms=650, max_colors=56, dither=False)

    # Synchronized 4-panel static snapshot SVG
    snap_bis = [0, len(br_idx) // 3, (2 * len(br_idx)) // 3, len(br_idx) - 1]
    fig, axes = plt.subplots(1, 4, figsize=(hs.WIDTH, 2.30), layout="constrained", sharey=True)
    for j, (ax, bi) in enumerate(zip(axes, snap_bis)):
        xy = profs[int(br_idx[bi])]
        ax.fill_between(xy[:, 0], -0.35, xy[:, 1], color=hs.TEAL, alpha=0.12)
        ax.axhline(0.0, color=hs.SLATE, ls=":", lw=0.75)
        ax.plot(xy[:, 0], xy[:, 1], color=hs.NAVY, lw=1.35)
        ax.set(xlim=(-np.pi, np.pi), ylim=(-0.35, 0.45),
               xticks=[-np.pi, 0, np.pi], xticklabels=[r"$-\pi$", "0", r"$\pi$"], xlabel="$kx$")
        ax.set_title(f"$H/L={br_s[bi]:.3f}$\n$c={br_c[bi]:.4f}$", loc="left", fontsize=7.9)
        if j == 0:
            ax.set_ylabel("Elevation  $ky$")
    save(fig, "tut_waves_anim",
         "Four deep-water Babenko-Stokes waves along the continuation branch from gentle linear swell to steep nonlinear gravity waves at H over L equal to 0.095, showing crest sharpening and trough flattening.")


def main():
    tut_folds_geometry()
    tut_folds_bratu_bem()
    tut_folds_anim()
    tut_anm_pade_pole()
    tut_anm_bratu_jet()
    tut_anm_anim()
    tut_branching_transcritical()
    tut_branching_deflation()
    tut_branching_anim()
    tut_waves_whitham()
    tut_waves_bernoulli()
    tut_waves_anim()
    print("Generated 8 new static SVG illustrations and 4 synchronized GIF/SVG animations for WaveContinuation tutorials.")


if __name__ == "__main__":
    main()
