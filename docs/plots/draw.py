# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
"""Draw the five figures from the measurements shared by both editions."""

import json
import os

os.environ.setdefault("MPLBACKEND", "Agg")
from style import docs, hs, np, plt, save
from matplotlib.ticker import NullFormatter, NullLocator

numbers = json.loads((docs / "numbers.json").read_text(encoding="utf-8"))
# Libertine at the final manual width. The vendored save function runs
# hs.check_overlaps and makes a transparent, accessible, self-contained SVG.
hs.configure(9.0, family="libertine", usetex=False)
plt.rcParams.update({"svg.hashsalt": "WaveContinuation", "svg.fonttype": "path",
                     "axes.unicode_minus": True, "legend.columnspacing": 1.0,
                     "legend.handlelength": 1.6, "legend.handletextpad": .45})


def value(key):
    return numbers[key]["value"]


def read(key):
    path = docs / "data" / (key + ".csv")
    data = np.genfromtxt(path, delimiter=",", names=True, skip_header=1)
    if not all(np.isfinite(data[name]).all() for name in data.dtype.names):
        raise ValueError(f"Nonfinite data in {path}")
    return data.view(np.recarray)


def pair(height=2.98):
    fig, axes = plt.subplots(1, 2, figsize=(hs.WIDTH, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=.07, h_pad=.04, wspace=.04)
    return fig, *axes


def heading(ax, name, columns=2, **kw):
    hs.panel(ax, name, pad=29 if columns else 7)
    if columns:
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=columns, **kw)


def write(fig, key, description):
    # Freeze the measured layout before the vector backend changes the
    # font metrics. Repeat the collision test inside the SVG writer.
    problems = hs.check_overlaps(fig)
    if problems:
        raise ValueError(f"{key}: {problems}")
    fig.set_layout_engine("none")
    save(fig, key, description)
    print(f"{key}.svg   zero overlaps")


def callout(ax, label, point, text, color=hs.SLATE, align="center"):
    ax.annotate(label, xy=point, xytext=text, ha=align, va="center", color=color,
                fontsize=8.5, arrowprops={"arrowstyle": "-", "color": color,
                                         "lw": .75, "shrinkA": 2.0, "shrinkB": 3.5})


def method_plot(ax, data, x, y, prefix):
    palc = data.method == 0
    anm = data.method == 1
    ends = anm & (data.anchor == 1) & (data.index > 0)
    steps, arcs = value(prefix + "PalcSteps"), value(prefix + "AnmArcs")
    assert palc.sum() == steps + 1 and ends.sum() == arcs
    # The small circles are every accepted PALC step. The open squares
    # identify ANM endpoints, including the common stopping section.
    ax.plot(x[anm], y[anm], color=hs.NAVY, lw=1.1)
    ax.plot(x[palc][1:], y[palc][1:], "o", ms=1.85, mec=hs.WINE, mfc="white",
            mew=.65, label=f"PALC  {steps} steps", zorder=3)
    ax.plot(x[ends], y[ends], "s", ms=4.1, mec=hs.NAVY, mfc="white",
            mew=1.0, label=f"ANM  {arcs} arcs", zorder=4)
    return steps, arcs


def bratu():
    b, g = read("bratu_branch"), read("bratu_convergence")
    fig, left, right = pair()
    steps, arcs = method_plot(left, b, b.centre, b["lambda"], "bratu")
    fold = g[g.N == 64][0]
    point = (fold.centre, fold.lambda_c)
    left.plot(*point, "D", ms=4.7, mfc=hs.TEAL, mec="white", mew=.6, zorder=6)
    callout(left, rf"$\lambda_c(64)={fold.lambda_c:.5f}$", point, (1.18, 2.22), hs.TEAL)
    left.set(xlabel=r"Centre value  $u(1/2)$", ylabel=r"Load  $\lambda$",
             xlim=(-.08, 2.08), ylim=(-.12, 3.83), xticks=[0, .5, 1., 1.5, 2.],
             yticks=[0, 1, 2, 3])
    heading(left, "(a)  Bratu fold on 64 intervals", handlelength=1)
    right.set(xscale="log", yscale="log")
    right.plot(g.N, g.error, color=hs.NAVY, marker="o", mfc="white", lw=1.45,
               label="Measured", zorder=4)
    right.plot(g.N, 2.35*g.error[0]*(g.N[0]/g.N)**2, color=hs.WINE, ls=hs.DASHES[1],
               lw=1.3, label=r"$N^{-2}$ guide")
    right.set(xlabel=r"Intervals  $N$", ylabel=r"Load error  $|\lambda_c(N)-\lambda_c|$",
              xlim=(13.8, 149), ylim=(7e-5, 2.7e-2), yticks=[1e-4, 1e-3, 1e-2])
    right.set_xticks(g.N, [str(int(v)) for v in g.N])
    right.xaxis.set_minor_locator(NullLocator())
    right.yaxis.set_minor_formatter(NullFormatter())
    hs.grid(right)
    heading(right, "(b)  Convergence to the continuum")
    write(fig, "bratu_fold",
          f"Both paths cross the Bratu fold at load {fold.lambda_c:.6f}. "
          f"The same interval takes {steps} PALC steps or {arcs} ANM arcs. "
          "Doubling the grid resolution cuts the critical load error by a factor of four.")


def bordered():
    d = read("bordered_comparison")
    fig, left, right = pair(3.10)
    names = ("BED", "BEC", "BEM", "Direct")
    # A separate band displays exact zeros without treating them as small
    # positive measurements. Nested markers denote identical results.
    markers = ("s", "D", "o", "+")
    sizes = (4.5, 7.4, 4.9, 3.5)
    colors = (hs.WINE, hs.TEAL, hs.NAVY, hs.OCHRE)
    styles = (hs.DASHES[1], hs.DASHES[2], hs.DASHES[0], hs.DASHES[3])
    zero = 1e-10
    for ax, key, ylabel, title in (
            (left, "backward", "Normwise backward error", "(a)  Residual of the full system"),
            (right, "y_error", r"State error  $|y+1|$", "(b)  Loss of the state component")):
        ax.set(xscale="log", yscale="log", xlabel=r"Core pivot  $\varepsilon$", ylabel=ylabel,
               xlim=(2.8, 3.6e-9), ylim=(3e-11, 4.5), xticks=10.**np.arange(0, -9, -2))
        ax.set_yticks([zero, 1e-8, 1e-6, 1e-4, 1e-2, 1],
                      ["0", r"$10^{-8}$", r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", "1"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axhspan(3e-11, 3.4e-10, color=hs.SAND, lw=0)
        for i, name in enumerate(names):
            y = d[name.lower()+"_"+key]
            pos = y > 0
            ax.plot(d.epsilon, np.where(pos, y, np.nan), color=colors[i],
                    ls=styles[i], lw=1.1, zorder=2)
            ax.plot(d.epsilon, np.where(pos, y, zero), marker=markers[i],
                    label=name, ls="none", mec=colors[i], mfc="none",
                    ms=sizes[i], mew=1.0, zorder=3+i)
        heading(ax, title, columns=0)
    fig.legend(*left.get_legend_handles_labels(), loc="outside upper center",
               ncol=4, handlelength=1.1, columnspacing=1.9)
    fig.supxlabel("Shaded strips show exact zeros. Nested symbols mark equal values.",
                  fontsize=8.3, color=hs.SLATE)
    write(fig, "bordered_stability",
          "For the Float32 fold matrix the exact state is minus one. "
          "At the smallest pivot both simple eliminations lose the entire state. "
          "Mixed elimination and the direct solve retain it. Shaded strips show exact zeros.")


def pade():
    d, s = read("anm_pade_arc"), read("scurve_comparison")
    fig, left, right = pair(3.1)
    t, end, radius, pole, tol = d.taylor_end[0], d.pade_end[0], d.radius[0], d.forward_pole[0], d.tol[0]
    assert t < radius < end < pole
    left.set(yscale="log", xlabel=r"Tangent coordinate  $a$",
             ylabel=r"Residual  $\|R\|_\infty$", xlim=(-.025, 1.045), ylim=(1e-25, 2e4),
             yticks=10.**np.arange(-24, 1, 6), xticks=[0, .25, .5, .75, 1.])
    left.yaxis.set_minor_locator(NullLocator())
    left.axvspan(end, pole, color=hs.SAND, lw=0)
    left.axvline(radius, color=hs.SLATE, ls=":", lw=1)
    left.axvline(pole, color=hs.WINE, ls=":", lw=1.1)
    left.axhline(tol, color=hs.MIST, lw=1)
    left.text(.72, 2.5*tol, rf"$10^{{{int(np.log10(tol))}}}$ limit", ha="center", fontsize=8, color=hs.SLATE)
    left.plot(d.a[1:], d.taylor[1:], color=hs.WINE, ls=hs.DASHES[1], label="Taylor")
    left.plot(d.a[1:], d.pade[1:], color=hs.NAVY, ls="-", label="Vector Padé")
    left.plot(t, d.taylor[d.a == t][0], "s", mfc="white", mec=hs.WINE, ms=4)
    left.plot(end, d.pade[-1], "o", mfc="white", mec=hs.NAVY, ms=4.5)
    callout(left, "Radius  0.5", (radius, 1e-16), (.30, 2e-20))
    callout(left, "Pole  1", (pole, 1e-20), (.77, 1e-22), hs.WINE)
    callout(left, "End  0.95", (end, d.pade[-1]), (.78, 2e-15), hs.NAVY)
    heading(left, "(a)  Rational extension of one arc")
    steps, arcs = method_plot(right, s, s.u, s.p, "scurve")
    right.set(xlabel=r"State  $u$", ylabel=r"Parameter  $p$", xlim=(-1.51,1.51),
              ylim=(-1.52,1.52), xticks=[-1,0,1], yticks=[-1,0,1])
    heading(right, r"(b)  Two folds of $p=u^3-u$", handlelength=1)
    write(fig, "anm_pade_arc",
          "The Taylor and Padé residuals are measured along the same tangent. "
          "The Taylor radius is 0.5. The Padé arc reaches 0.95 and stops before the pole at 1. "
          f"The cubic branch takes {arcs} ANM arcs or {steps} PALC steps.")


def switching():
    pf, iso = read("pitchfork"), read("deflation_isola")
    fig, left, right = pair(3.)
    for ax, d in ((left,pf),(right,iso)):
        primary = d[d.branch == 0]
        ax.plot(primary.p, primary.u, color=hs.NAVY, lw=1.5, label="Primary")
        ax.set(xlabel=r"Parameter  $p$", ylabel=r"State  $u$")
    bp = pf[pf.branch == 2][0]
    for sign in (1,-1):
        arm = pf[pf.branch == sign]
        left.plot(np.r_[bp.p,arm.p], np.r_[bp.u,arm.u], lw=1.4,
                  color=hs.WINE, ls=hs.DASHES[1], label="Switched" if sign == 1 else None)
    left.plot(bp.p, bp.u, "D", mfc=hs.TEAL, mec="white", ms=5.6, mew=.65)
    callout(left, "BP", (bp.p,bp.u), (-.28,.55), hs.TEAL)
    left.set(xlim=(-.59,1.59), ylim=(-1.38,1.38), xticks=[-.5,0,.5,1.,1.5],
             yticks=[-1,-.5,0,.5,1])
    heading(left, "(a)  Switching at a pitchfork")
    ring = iso[iso.branch == 1]
    found = iso[iso.branch == 2]
    right.plot(ring.p, ring.u, lw=1.5, color=hs.WINE, ls=hs.DASHES[1], label="Isola")
    right.plot(found.p, found.u, "D", mfc="white", mec=hs.TEAL, ms=4.3, label="Roots")
    right.set(xlim=(-.38,2.38), ylim=(-.18,2.58), aspect="equal",
              xticks=[0,.5,1.,1.5,2.], yticks=[0,1,2])
    heading(right, "(b)  Discovery by deflation", 3, handlelength=1.1)
    write(fig, "branching_isola",
          "Switching at the pitchfork gives the two signs of the secondary state. "
          "Starting only at the origin, deflation also discovers a disconnected circle. "
          "Diamonds on the right are deflated solutions. The circle turns at 0.5 and 1.5.")


def scientific(x):
    mantissa, power = f"{x:.2e}".split("e")
    return rf"$\mathrm{{{mantissa}}}\times10^{{{int(power)}}}$"


def waves():
    w, u = read("whitham_branch"), read("whitham_profiles")
    st, sol = read("stokes_branch"), read("solitary_euler")
    fig = plt.figure(figsize=(hs.WIDTH, 3.76), layout="constrained")
    layout = fig.add_gridspec(2, 2, height_ratios=(2.35, 1.), width_ratios=(1., 1.09))
    fig.get_layout_engine().set(w_pad=.07, h_pad=.05, wspace=.025)
    left = fig.add_subplot(layout[:, 0])
    right = fig.add_subplot(layout[0, 1])
    checks = fig.add_subplot(layout[1, 1])
    low, vmax, high, mid = (w[w.landmark == i][0] for i in range(1,5))
    left.plot(w.H, w.c, color=hs.NAVY, lw=1.55, label=r"$B=0$")
    left.plot(w.H, w.c_tilde, color=hs.WINE, lw=1.55, ls=hs.DASHES[1], label="Zero mean")
    for r, speed, label, pos, mark, color in (
            (low, low.c, r"Minimum $c$", (.39,.741), "o", hs.NAVY),
            (vmax, vmax.c, r"Maximum $V_2$", (.57,.834), "D", hs.TEAL),
            (high, high.c_tilde, r"Maximum $\tilde c$", (.46,1.008), "s", hs.WINE)):
        left.plot(r.H, speed, mark, mfc="white", mec=color, ms=4.3, mew=1.15, zorder=4)
        callout(left, label, (r.H,speed), pos, color)
    left.set(xlabel=r"Wave height  $H$", ylabel="Speed", xlim=(0,.755), ylim=(.721,1.028),
             xticks=[0,.2,.4,.6], yticks=[.75,.8,.85,.9,.95,1.])
    heading(left, "(a)  Three distinct turning points")
    for i, (y, height) in enumerate(((u.moderate, mid.H),(u.c_min, low.H),
                                      (u.c_tilde_max,high.H))):
        right.plot(u.x/np.pi, y, color=hs.SERIES[i], ls=hs.DASHES[i], lw=1.45,
                   label=f"{height:.3f}")
    right.set(xlabel=r"Position  $x/\pi$", ylabel=r"Elevation  $\varphi$",
              xticks=[-1,-.5,0,.5,1], yticks=[-.2,0,.2,.4], xlim=(-1.04,1.04), ylim=(-.32,.56))
    heading(right, r"(b)  Whitham profiles by height $H$", 3, handlelength=1.1)
    # An external two-row table reports the largest absolute discrepancy
    # of the independently differentiated invariants on each Euler branch.
    checks.set_axis_off()
    checks.set(xlim=(0,1), ylim=(0,1))
    checks.text(0.,.84,"Maximum error along each Euler branch", fontsize=9., va="center")
    checks.plot([0,1],[.657,.657],color=hs.MIST,lw=.7)
    for y, name, expression, error in (
            (.445,"Stokes",r"$|dE/dI-c|$",st.ratio_error.max()),
            (.111,"Solitary",r"$|dE/d(I-\Gamma)-F|$",sol.ratio_error.max())):
        checks.text(0., y, name, fontsize=8.3, va="center")
        checks.text(.235, y, expression, fontsize=8.3, va="center")
        checks.text(1., y, scientific(error), fontsize=8.3, va="center", ha="right")
    write(fig, "whitham_stokes_waves",
          f"The Whitham speed minimum, squared norm maximum and zero-mean speed maximum "
          f"occur at heights {low.H:.5f}, {vmax.H:.5f} and {high.H:.5f} on 128 modes. "
          "Three profiles at zero integration constant show the crest sharpening. "
          "The Euler checks differentiate energy against impulse for Stokes waves "
          "and against impulse minus circulation for solitary waves.")


if __name__ == "__main__":
    for draw in (bratu, bordered, pade, switching, waves):
        draw()
