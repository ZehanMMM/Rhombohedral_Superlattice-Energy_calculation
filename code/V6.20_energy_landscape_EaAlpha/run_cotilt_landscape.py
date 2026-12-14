"""Energy of the 16 nm rh superlattice when it is tilted together with its nanocubes (SI Figure S18C).

The lattice and its nanocubes are rotated together by theta about an axis
u(psi) = (0, cos psi, sin psi) perpendicular to B (lab x).  The registry of
the energy minimum (a = 20.35 nm, alpha = 73.7 deg, gamma = -13.5 deg) is
kept, so the vdW and steric terms do not change.  The common moment direction
m is re-minimised at every (theta, psi) against

    Zeeman       -mu B m_x
    anisotropy   K1 V (m1^2 m2^2 + m2^2 m3^2 + m3^2 m1^2), m_i in the cube frame
    dipolar      over the 26-neighbour shell (the S13 convention), or
                 converged over a sphere of radius 24 a (Lorentz sum)

with Ms = 285 kA/m.  At theta = 0 the cube [111] axis lies along B.

Cases: B = 0.5 and 0.05 T, K1 = -2.0e4 and -1.1e4 J/m3, 26-neighbour and
converged dipole; theta = 0-30 deg in 1.5 deg steps, psi = 30-90 deg.
Panel C of SI Figure S18 is the 0.5 T, K1 = -2.0e4 J/m3, 26-neighbour
curve at psi = 30 deg, the direction of the observed tilt.

theta_obs is the angle at which g(1, 1.4, 1) of the superlattice lies along
B (13.8 deg at the minimum).  The printed summary gives dE and the moment
tilt from B at theta_obs, psi = 30 deg, for every case.

    python run_cotilt_landscape.py           # ~6 min

Reads R_report.json and R_figure_report.json, and writes
cotilt_landscape.csv to outputs/V6.20_energy_landscape_EaAlpha/brush_vdw/.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

import v620_repulsion_fit as rf

OUTPUT_DIR = (
    Path(__file__).resolve().parents[2]
    / "outputs" / "V6.20_energy_landscape_EaAlpha" / "brush_vdw"
)
X = np.array([1.0, 0.0, 0.0])                      # field direction (lab)
THETAS = np.arange(0.0, 30.01, 1.5)
PSIS = (30.0, 45.0, 60.0, 75.0, 90.0)
CASES = [(B, K1, lorentz) for B in (0.5, 0.05) for K1 in (-2.0e4, -1.1e4) for lorentz in (False, True)]
N_LORENTZ = 24


def load_model():
    report = json.loads((OUTPUT_DIR / "R_report.json").read_text("utf-8"))
    figure = json.loads((OUTPUT_DIR / "R_figure_report.json").read_text("utf-8"))
    fitted = dict(report["fitted"])
    fitted.setdefault("Ms_Apm", report["model"].get("Ms_Apm", rf.MS_SAMPLE_APM))
    minimum = figure["free_landscape_minimum"]
    return rf.steric_model(fitted, L_nm=16.0), minimum["a"], minimum["alpha"], minimum["gamma"]


def theta_observed(basis):
    """Angle between the three-fold axis and g(1, 1.4, 1) of the superlattice, deg."""
    recip = np.linalg.inv(basis).T                 # rows b_i
    g = recip.T @ np.array([1.0, 1.4, 1.0])
    threefold = basis.sum(axis=0)
    c = g @ threefold / np.linalg.norm(g) / np.linalg.norm(threefold)
    return float(np.degrees(np.arccos(c)))


def q_cubic(v):
    x, y, z = v ** 2
    return x * y + y * z + z * x


class CoTilt:
    def __init__(self):
        self.model, a0, alpha0, gamma0 = load_model()
        M = self.model
        self.kT = M.kT
        self.volume = M.L ** 3
        self.mu = M.Ms * self.volume
        self.dd_coeff = M.Cmag * M.mu_magnitude ** 2
        self.Q0 = M.orientation(gamma0)            # columns: cube axes in the lab frame
        assert abs(abs((self.Q0 @ np.ones(3) / np.sqrt(3)) @ X) - 1.0) < 1e-9   # cube [111] // B
        basis = M.basis(a0, alpha0)
        self.a0, self.alpha0, self.gamma0 = a0, alpha0, gamma0
        self.theta_obs = theta_observed(basis)
        r = np.arange(-1, 2)
        n = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
        n = n[np.any(n != 0, axis=1)]
        n = n[(n @ np.array([9, 3, 1])) > 0]       # the 13 bonds, one of each +/- pair
        self.shell = n @ basis
        self.d_shell = np.linalg.norm(self.shell, axis=1)
        r = np.arange(-N_LORENTZ, N_LORENTZ + 1)
        n = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
        vol = abs(np.linalg.det(basis))
        inscribed = N_LORENTZ * min(vol / np.linalg.norm(np.cross(basis[(i + 1) % 3], basis[(i + 2) % 3]))
                                    for i in range(3))
        rv = n @ basis
        d = np.linalg.norm(rv, axis=1)
        keep = (d > 0) & (d < inscribed)
        self.sphere, self.d_sphere = rv[keep], d[keep]

    def dipole(self, R, m, lorentz):
        """Dipolar energy per particle, kBT; m is the common moment direction (lab)."""
        if lorentz:                                # every pair counted twice
            c = ((self.sphere @ R.T) @ m) / self.d_sphere
            return 0.5 * self.dd_coeff * float(np.sum((1 - 3 * c ** 2) / self.d_sphere ** 3)) / self.kT
        c = ((self.shell @ R.T) @ m) / self.d_shell   # 13 bonds = 26 neighbours / 2
        return self.dd_coeff * float(np.sum((1 - 3 * c ** 2) / self.d_shell ** 3)) / self.kT

    def energy(self, R, m, B, K1, lorentz):
        m_cube = (R @ self.Q0).T @ m
        return (-self.mu * B * m[0] + K1 * self.volume * q_cubic(m_cube)) / self.kT + self.dipole(R, m, lorentz)

    def relax_moment(self, R, B, K1, lorentz):
        """Minimum over the moment direction; returns (E in kBT, moment tilt from B in deg)."""
        def f(x):
            th, ph = x
            m = np.array([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)])
            return self.energy(R, m, B, K1, lorentz)
        best = None
        for ph0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            res = minimize(f, x0=[0.05, ph0], method="Nelder-Mead",
                           options=dict(xatol=1e-6, fatol=1e-8, maxiter=400))
            if best is None or res.fun < best.fun:
                best = res
        return float(best.fun), float(abs(np.degrees(best.x[0])))


def rotation(theta_deg, psi_deg):
    axis = np.array([0.0, np.cos(np.radians(psi_deg)), np.sin(np.radians(psi_deg))])
    return Rotation.from_rotvec(np.radians(theta_deg) * axis).as_matrix()


def main():
    model = CoTilt()
    print(f"minimum a = {model.a0:.3f} nm, alpha = {model.alpha0:.2f} deg, gamma = {model.gamma0:.2f} deg; "
          f"g(1,1.4,1) // B at theta_obs = {model.theta_obs:.3f} deg")
    rows = []
    for B, K1, lorentz in CASES:
        E0, _ = model.relax_moment(np.eye(3), B, K1, lorentz)
        for psi in PSIS:
            for theta in THETAS:
                E, tilt = model.relax_moment(rotation(theta, psi), B, K1, lorentz) if theta > 0 else (E0, 0.0)
                rows.append(dict(B_T=B, K1_Jpm3=K1, dipole="converged" if lorentz else "26-neighbour",
                                 psi_deg=psi, theta_deg=float(theta), dE_kBT=E - E0, moment_tilt_deg=tilt))
    path = OUTPUT_DIR / "cotilt_landscape.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path.name}")

    print(f"\ndE (kBT per particle) at theta_obs = {model.theta_obs:.2f} deg, psi = 30 deg "
          f"(linear interpolation), and the lowest dE over theta > 0, all psi")
    for B, K1, lorentz in CASES:
        dipole = "converged" if lorentz else "26-neighbour"
        case = [r for r in rows if r["B_T"] == B and r["K1_Jpm3"] == K1 and r["dipole"] == dipole]
        line = sorted((r for r in case if r["psi_deg"] == 30.0), key=lambda r: r["theta_deg"])
        t = np.array([r["theta_deg"] for r in line])
        e = np.interp(model.theta_obs, t, [r["dE_kBT"] for r in line])
        tilt = np.interp(model.theta_obs, t, [r["moment_tilt_deg"] for r in line])
        lowest = min((r for r in case if r["theta_deg"] > 0), key=lambda r: r["dE_kBT"])
        print(f"  B {B:4.2f} T, K1 {K1:.1e} J/m3, {dipole:12s}: dE {e:5.2f}, moment {tilt:4.1f} deg from B; "
              f"lowest dE {lowest['dE_kBT']:.3f} at theta {lowest['theta_deg']:.1f}, psi {lowest['psi_deg']:.0f}")


if __name__ == "__main__":
    main()
