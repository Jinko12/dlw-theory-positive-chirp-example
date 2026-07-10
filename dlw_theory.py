from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import optimize, signal, special, stats


MEC2_EV = 510_998.95
K_E = 8.987_551_7923e9


@dataclass(frozen=True)
class DLWGeometry:
    eps_r: float
    a_outer_m: float
    b_inner_m: float
    length_m: float

    @property
    def xi(self) -> float:
        return self.b_inner_m / self.a_outer_m


def center_energy_to_gamma(initial_center_energy_eV: float) -> float:
    initial_center_energy_eV = float(initial_center_energy_eV)
    if initial_center_energy_eV <= MEC2_EV:
        raise ValueError("initial_center_energy_eV must exceed electron rest energy")
    return initial_center_energy_eV / MEC2_EV


def coerce_dlw_geometry(geometry: object) -> DLWGeometry:
    if isinstance(geometry, DLWGeometry):
        out = geometry
    elif isinstance(geometry, Mapping):
        required = ("eps_r", "a_outer_m", "b_inner_m", "length_m")
        missing = [name for name in required if name not in geometry]
        if missing:
            raise ValueError(f"DLW geometry mapping is missing keys: {missing}")
        out = DLWGeometry(
            eps_r=float(geometry["eps_r"]),
            a_outer_m=float(geometry["a_outer_m"]),
            b_inner_m=float(geometry["b_inner_m"]),
            length_m=float(geometry["length_m"]),
        )
    else:
        raise TypeError("geometry must be a DLWGeometry or mapping")

    if out.eps_r <= 1.0:
        raise ValueError("geometry.eps_r must be greater than 1")
    if out.a_outer_m <= 0.0 or out.b_inner_m <= 0.0 or out.length_m <= 0.0:
        raise ValueError("geometry radii and length must be positive")
    if out.b_inner_m >= out.a_outer_m:
        raise ValueError("geometry.b_inner_m must be smaller than geometry.a_outer_m")
    return out


def validate_phase_space_matrix(p: np.ndarray) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != 6:
        raise ValueError(f"p must have shape (6, N), got {arr.shape}")
    if arr.shape[1] < 10:
        raise ValueError("p must contain at least 10 particles")
    if not np.all(np.isfinite(arr)):
        raise ValueError("p contains non-finite values")
    return arr


def make_synthetic_gaussian_matrix(
    *,
    n_particle: int = 6000,
    sigma_z_m: float = 20e-6,
    sigma_delta: float = 1e-4,
    sigma_x_m: float = 30e-6,
    sigma_xp_rad: float = 20e-6,
    sigma_y_m: float = 30e-6,
    sigma_yp_rad: float = 20e-6,
    seed: int = 11,
) -> np.ndarray:
    n_particle = int(n_particle)
    if n_particle < 10:
        raise ValueError("n_particle must be at least 10")
    if sigma_z_m <= 0:
        raise ValueError("sigma_z_m must be positive")

    rng = np.random.default_rng(seed)
    mat = np.zeros((6, n_particle), dtype=float)
    mat[0, :] = rng.normal(0.0, float(sigma_x_m), n_particle)
    mat[1, :] = rng.normal(0.0, float(sigma_xp_rad), n_particle)
    mat[2, :] = rng.normal(0.0, float(sigma_y_m), n_particle)
    mat[3, :] = rng.normal(0.0, float(sigma_yp_rad), n_particle)
    mat[4, :] = rng.normal(0.0, float(sigma_z_m), n_particle)
    if sigma_delta:
        mat[5, :] = rng.normal(0.0, float(sigma_delta), n_particle)
    return mat


def make_synthetic_gaussian_beam_data(
    *,
    initial_center_energy_eV: float,
    charge_C: float,
    n_particle: int = 6000,
    sigma_z_m: float = 20e-6,
    sigma_delta: float = 1e-6,
    sigma_x_m: float = 30e-6,
    sigma_xp_rad: float = 20e-6,
    sigma_y_m: float = 30e-6,
    sigma_yp_rad: float = 20e-6,
    seed: int = 11,
) -> dict[str, object]:
    charge_C = float(charge_C)
    if charge_C == 0.0:
        raise ValueError("charge_C must be non-zero")

    p = make_synthetic_gaussian_matrix(
        n_particle=n_particle,
        sigma_z_m=sigma_z_m,
        sigma_delta=sigma_delta,
        sigma_x_m=sigma_x_m,
        sigma_xp_rad=sigma_xp_rad,
        sigma_y_m=sigma_y_m,
        sigma_yp_rad=sigma_yp_rad,
        seed=seed,
    )
    gamma0 = center_energy_to_gamma(initial_center_energy_eV)
    return {
        "p": p,
        "initial_center_energy_eV": float(initial_center_energy_eV),
        "initial_center_energy_GeV": float(initial_center_energy_eV) / 1e9,
        "initial_center_gamma": float(gamma0),
        "charge_C": abs(charge_C),
    }


def fit_core_chirp_matrix(p: np.ndarray, nsigma: float = 1.5) -> dict[str, float]:
    mat = validate_phase_space_matrix(p)
    z = mat[4, :]
    eta = mat[5, :]
    z0 = z - float(np.mean(z))
    sigma_z = float(np.std(z0))
    if sigma_z <= 0:
        raise ValueError("zero rms z in chirp fit")

    mask = np.abs(z0) <= float(nsigma) * sigma_z
    if int(mask.sum()) < 10:
        raise ValueError("too few particles in chirp fit window")

    slope, intercept, r_value, _p_value, std_err = stats.linregress(z[mask], eta[mask])
    return {
        "h": float(slope),
        "intercept": float(intercept),
        "r2": float(r_value**2),
        "std_err": float(std_err),
        "sigma_z_core_m": float(np.std(z[mask])),
        "n_core": int(mask.sum()),
    }


def bunch_profile_from_matrix(
    p: np.ndarray,
    *,
    n_bins: int = 110,
    pad_frac: float = 0.02,
) -> dict[str, object]:
    mat = validate_phase_space_matrix(p)
    z = mat[4, :]
    u = float(np.max(z)) - z
    span = float(np.max(u)) * (1.0 + float(pad_frac))
    if span <= 0:
        raise ValueError("zero longitudinal span")

    edges = np.linspace(0.0, span, int(n_bins) + 1)
    counts, _ = np.histogram(u, bins=edges)
    peak = float(np.max(counts))
    if peak <= 0:
        raise ValueError("empty line-density profile")

    return {
        "s_m": 0.5 * (edges[:-1] + edges[1:]),
        "rho": counts.astype(float) / peak,
        "span_m": span,
        "sigma_z_m": float(np.std(z)),
        "n_macro": int(z.size),
    }


def _ng_p0(x: np.ndarray | float, g: DLWGeometry) -> np.ndarray | float:
    xi = g.xi
    return (
        special.jv(0, x) * special.yv(0, xi * x)
        - special.yv(0, x) * special.jv(0, xi * x)
    )


def _ng_p0p_inner_arg(x: np.ndarray | float, g: DLWGeometry) -> np.ndarray | float:
    xi = g.xi
    return (
        special.jv(0, x) * special.yvp(0, xi * x, 1)
        - special.yv(0, x) * special.jvp(0, xi * x, 1)
    )


def _ng_D0(x: np.ndarray | float, g: DLWGeometry) -> np.ndarray | float:
    return x * _ng_p0p_inner_arg(x, g) + (x * x * g.xi / (2.0 * g.eps_r)) * _ng_p0(x, g)


_MODE_CACHE: dict[tuple[float, float, float, int], tuple[np.ndarray, np.ndarray]] = {}


def ng_modes(
    geometry: object,
    *,
    n_modes: int = 10,
    x_max: float = 260.0,
    n_scan: int = 500_000,
) -> tuple[np.ndarray, np.ndarray]:
    geom = coerce_dlw_geometry(geometry)
    key = (
        round(geom.eps_r, 12),
        round(geom.a_outer_m, 15),
        round(geom.b_inner_m, 15),
        int(n_modes),
    )
    if key in _MODE_CACHE:
        return _MODE_CACHE[key]

    xs = np.linspace(1e-6, float(x_max), int(n_scan))
    ys = _ng_D0(xs, geom)
    roots: list[float] = []
    for i in range(1, len(xs)):
        y0, y1 = ys[i - 1], ys[i]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if y0 == 0.0 or y0 * y1 < 0.0:
            try:
                root = optimize.brentq(
                    lambda xx: _ng_D0(xx, geom),
                    xs[i - 1],
                    xs[i],
                    xtol=1e-13,
                    rtol=1e-13,
                )
            except ValueError:
                continue
            if not roots or abs(root - roots[-1]) > 1e-4:
                roots.append(float(root))
                if len(roots) >= int(n_modes):
                    break

    x = np.asarray(roots, dtype=float)
    if x.size < int(n_modes):
        raise RuntimeError("insufficient Ng mode roots; increase x_max or n_scan")

    h = 1e-6 * np.maximum(1.0, np.abs(x))
    Dp = (_ng_D0(x + h, geom) - _ng_D0(x - h, geom)) / (2.0 * h)
    Fhat = (4.0 / (geom.eps_r * geom.xi)) * x * _ng_p0(x, geom) / Dp
    k = x / (geom.a_outer_m * np.sqrt(geom.eps_r - 1.0))
    amplitude = K_E / (geom.a_outer_m**2) * Fhat
    _MODE_CACHE[key] = (k, amplitude)
    return k, amplitude


def theoretical_dlw_wake_curve(
    p: np.ndarray,
    geometry: object,
    *,
    n_bins: int = 110,
    n_grid: int = 8192,
    n_modes: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    geom = coerce_dlw_geometry(geometry)
    profile = bunch_profile_from_matrix(p, n_bins=n_bins)
    s_profile = np.asarray(profile["s_m"], dtype=float)
    rho_profile = np.asarray(profile["rho"], dtype=float)
    span = float(s_profile[-1])
    du = span / int(n_grid)
    u_grid = np.arange(int(n_grid), dtype=float) * du

    lam = np.interp(u_grid, s_profile, rho_profile, left=0.0, right=0.0)
    total = float(lam.sum() * du)
    if total <= 0.0:
        raise ValueError("empty interpolated line-density profile")
    lam = lam / total

    k, amplitude = ng_modes(geom, n_modes=n_modes)
    point_wake = np.sum(
        amplitude[:, None] * np.cos(k[:, None] * u_grid[None, :]),
        axis=0,
    )
    conv = signal.fftconvolve(lam, point_wake, mode="full")[: int(n_grid)] * du
    conv = conv - 0.5 * lam * point_wake[0] * du
    v_dec_V_per_C = -conv * geom.length_m
    wake_V_per_nC = v_dec_V_per_C * 1e-9

    diag: dict[str, object] = {
        "model": "ng_analytic_dlw",
        "geometry": {
            "eps_r": float(geom.eps_r),
            "a_outer_m": float(geom.a_outer_m),
            "b_inner_m": float(geom.b_inner_m),
            "length_m": float(geom.length_m),
        },
        "profile_s_m": np.asarray(profile["s_m"], dtype=float),
        "profile_rho": np.asarray(profile["rho"], dtype=float),
        "profile_span_m": float(profile["span_m"]),
        "profile_sigma_z_m": float(profile["sigma_z_m"]),
        "n_bins": int(n_bins),
        "n_grid": int(n_grid),
        "n_modes": int(n_modes),
        "wake_units": "V/nC",
    }
    return u_grid, wake_V_per_nC, diag


def apply_dlw_wake_to_matrix(
    p: np.ndarray,
    geometry: object,
    *,
    initial_center_energy_eV: float,
    charge_C: float,
    n_bins: int = 110,
    n_grid: int = 8192,
    n_modes: int = 10,
    nsigma: float = 1.5,
    require_positive: bool = False,
    return_diag: bool = False,
):
    p_in = validate_phase_space_matrix(p)
    gamma0 = center_energy_to_gamma(initial_center_energy_eV)
    charge_C = float(charge_C)
    if charge_C == 0.0:
        raise ValueError("charge_C must be non-zero")

    chirp_before = fit_core_chirp_matrix(p_in, nsigma=nsigma)
    u_grid_m, wake_V_per_nC, wake_diag = theoretical_dlw_wake_curve(
        p_in,
        geometry,
        n_bins=n_bins,
        n_grid=n_grid,
        n_modes=n_modes,
    )

    z = p_in[4, :]
    u_particle = float(np.max(z)) - z
    q_nC = abs(charge_C) / 1e-9
    delta_wake = (
        q_nC
        * np.interp(
            u_particle,
            u_grid_m,
            wake_V_per_nC,
            left=0.0,
            right=float(wake_V_per_nC[-1]),
        )
    ) / float(initial_center_energy_eV)

    p_out = np.array(p_in, dtype=float, copy=True)
    p_out[5, :] = p_out[5, :] + delta_wake
    chirp_after = fit_core_chirp_matrix(p_out, nsigma=nsigma)

    if require_positive and chirp_after["h"] <= 0.0:
        raise RuntimeError(
            "the selected beam/geometry did not produce positive chirp: "
            f"h={chirp_after['h']:.6g} 1/m"
        )

    diag: dict[str, object] = {
        **wake_diag,
        "input_type": "matrix_6xn",
        "matrix_convention": ["x", "xp", "y", "yp", "z", "delta"],
        "initial_center_energy_eV": float(initial_center_energy_eV),
        "initial_center_energy_GeV": float(initial_center_energy_eV) / 1e9,
        "initial_center_gamma": float(gamma0),
        "charge_C": abs(charge_C),
        "E0_eV": float(initial_center_energy_eV),
        "DeltaE_eV_min": float(np.min(delta_wake)) * float(initial_center_energy_eV),
        "DeltaE_eV_max": float(np.max(delta_wake)) * float(initial_center_energy_eV),
        "delta_wake_min": float(np.min(delta_wake)),
        "delta_wake_max": float(np.max(delta_wake)),
        "u_grid_m": np.asarray(u_grid_m, dtype=float),
        "delta_wake_grid": (q_nC * np.asarray(wake_V_per_nC, dtype=float))
        / float(initial_center_energy_eV),
        "wake_u_grid_m": np.asarray(u_grid_m, dtype=float),
        "wake_W_V_per_nC": np.asarray(wake_V_per_nC, dtype=float),
        "chirp_before": chirp_before,
        "chirp_after": chirp_after,
        "route": [
            "bunch_profile_from_matrix",
            "ng_modes",
            "theoretical_dlw_wake_curve",
            "apply_delta_wake_to_matrix_row_5",
        ],
        "uses_numerical_runner": False,
    }
    if return_diag:
        return p_out, diag
    return p_out


__all__ = [
    "DLWGeometry",
    "K_E",
    "MEC2_EV",
    "apply_dlw_wake_to_matrix",
    "bunch_profile_from_matrix",
    "center_energy_to_gamma",
    "coerce_dlw_geometry",
    "fit_core_chirp_matrix",
    "make_synthetic_gaussian_beam_data",
    "make_synthetic_gaussian_matrix",
    "ng_modes",
    "theoretical_dlw_wake_curve",
    "validate_phase_space_matrix",
]
