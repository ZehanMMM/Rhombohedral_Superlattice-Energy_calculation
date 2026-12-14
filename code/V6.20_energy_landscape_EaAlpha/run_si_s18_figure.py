"""SI Figure S18 (panels A-C), JACS format.

(A), (B) as in run_si_s16_figure.py (the same figure under its earlier number,
    panels A and B only): energy components against the nearest surface
    separation D at alpha = 74.0 deg, and the vdW energy against alpha.
(C) Energy change when the superlattice and its nanocubes are tilted together
    by theta about an axis perpendicular to B, with the moment direction
    re-minimised (0.5 T, K1 = -2.0e4 J/m3, 26-neighbour dipole, psi = 30 deg,
    the direction of the observed tilt), from cotilt_landscape.csv
    (run_cotilt_landscape.py).  The star marks B // g(1,1.4,1) of the
    superlattice.

JACS artwork: Arial, 7.0 in double-column width, white legend boxes, 600 dpi
RGB TIFF (LZW) + vector PDF with embedded TrueType fonts + PNG.  Writes
R_SI_S18 (combined) and R_SI_S18_A, _B, _C (single panels).

    python run_cotilt_landscape.py   # panel C data, ~6 min
    python run_si_s18_figure.py      # ~1 min
"""
import csv
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import v620_repulsion_fit as rf
from run_cotilt_landscape import theta_observed
from run_repulsion_figure import JACS_RC, JACS_WIDTH_IN
from run_si_s16_figure import COLOURS, DEFAULT_DIR, FIXED_GAP_NM, fixed_gap_scan, read

RC = {**JACS_RC, "pdf.fonttype": 42, "ps.fonttype": 42}
LEG = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
PANEL_IN = (2.4, 2.4)
MINUS = mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))


def cotilt_curve(out):
    with (out / "cotilt_landscape.csv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if float(r["B_T"]) == 0.5 and float(r["K1_Jpm3"]) == -2.0e4
                and r["dipole"] == "26-neighbour" and float(r["psi_deg"]) == 30.0]
    rows.sort(key=lambda r: float(r["theta_deg"]))
    return np.array([float(r["theta_deg"]) for r in rows]), np.array([float(r["dE_kBT"]) for r in rows])


def panel_a(ax, gap, fitted):
    d = gap["gap_nm"]
    for key, label in (("Dipole_kBT", "Dipole"), ("VdW6_kBT", "VdW"), ("Steric_kBT", "Steric")):
        ax.plot(d, gap[key], color=COLOURS[label], lw=1.1, label=label)
    ax.plot(d, gap["Interaction_kBT"], color="black", lw=1.6, label="Dipole + VdW + Steric")
    ax.axvline(fitted["gap_at_target_nm"], color="0.45", lw=1.0, ls=":", label=r"$D_{\mathrm{eq}}$")
    ax.axhline(0.0, color="0.5", lw=0.7)
    ax.set_xlim(2.0, 7.0); ax.set_ylim(-8.0, 6.0)
    ax.set_xlabel(r"$D$ (nm)"); ax.set_ylabel(r"Energy per particle ($k_BT$)")
    ax.legend(loc="upper right", ncol=1, fontsize=5.8, handlelength=1.6, borderaxespad=0.3, labelspacing=0.3, **LEG)


def panel_b(ax, profile, scan):
    ax.plot(profile["alpha_deg"], profile["VdW6_kBT"], color=COLOURS["VdW"], lw=1.1, label=r"$a$, $\gamma$ relaxed")
    ax.plot(scan[:, 0], scan[:, 3], color=COLOURS["VdW"], lw=1.1, ls="--", label=r"$D$ = 3.3 nm, $\gamma$ = 0°")
    ax.set_xlim(60.0, 90.0); ax.set_xlabel(r"$\alpha$ (°)"); ax.set_ylabel(r"VdW energy per particle ($k_BT$)")
    ax.legend(loc="upper right", **LEG)


def panel_c(ax, curve, theta_obs):
    t, e = curve
    ax.plot(t, e, color="black", lw=1.3)
    ax.plot([theta_obs], [np.interp(theta_obs, t, e)], "*", ms=8, mfc="white", mec="black", mew=0.9,
            label=r"$\mathbf{B}$ // $\mathbf{g}_{1,1.4,1}^{\mathrm{SL}}$")
    ax.set_xlim(0.0, 30.0); ax.set_ylim(-0.1, 4.2)
    ax.set_xlabel(r"Superlattice tilt $\theta$ (°)"); ax.set_ylabel(r"$\Delta E$ per particle ($k_BT$)")
    ax.legend(loc="upper left", **LEG)


def finish(ax, letter=None):
    ax.grid(alpha=0.25)
    ax.yaxis.set_major_formatter(MINUS)
    if letter:
        ax.text(-0.2, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")


def save(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=600)
    fig.savefig(stem.with_suffix(".tif"), bbox_inches="tight", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    with Image.open(stem.with_suffix(".tif")) as image:
        flat = Image.new("RGB", image.size, "white")
        flat.paste(image, mask=image.getchannel("A") if "A" in image.getbands() else None)
    flat.save(stem.with_suffix(".tif"), compression="tiff_lzw", dpi=(600, 600))
    print(f"wrote {stem.name}.pdf/.png/.tif")


def main():
    out = DEFAULT_DIR.resolve()
    report = json.loads((out / "R_report.json").read_text("utf-8"))
    minimum = json.loads((out / "R_figure_report.json").read_text("utf-8"))["free_landscape_minimum"]
    fitted = dict(report["fitted"])
    fitted.setdefault("Ms_Apm", report["model"].get("Ms_Apm", rf.MS_SAMPLE_APM))
    model = rf.steric_model(fitted, L_nm=16.0)
    gap = read(out / "R3_energy_versus_gap.csv")
    profile = read(out / "R_alpha_profile.csv")
    scan = fixed_gap_scan(model, np.arange(60.0, 90.0 + 1e-9, 1.0), FIXED_GAP_NM)
    theta_obs = theta_observed(model.basis(minimum["a"], minimum["alpha"]))
    curve = cotilt_curve(out)
    print(f"theta_obs = {theta_obs:.3f} deg, dE there = {np.interp(theta_obs, *curve):.3f} kBT per particle")
    panels = {"A": lambda ax: panel_a(ax, gap, fitted), "B": lambda ax: panel_b(ax, profile, scan),
              "C": lambda ax: panel_c(ax, curve, theta_obs)}
    with mpl.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(JACS_WIDTH_IN, 2.6))
        fig.subplots_adjust(wspace=0.42)
        for ax, (letter, draw) in zip(axes, panels.items()):
            draw(ax); finish(ax, letter)
        save(fig, out / "R_SI_S18")
        for letter, draw in panels.items():
            fig, ax = plt.subplots(figsize=PANEL_IN)
            draw(ax); finish(ax)
            save(fig, out / f"R_SI_S18_{letter}")


if __name__ == "__main__":
    main()
