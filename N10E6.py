#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================================
# agc_kuramoto_network.py
# =============================================================================
#
# Kuramoto--Sakaguchi simulation of energy percolation in hybrid Ag/C plasmonic
# nanoparticle networks, with Mie-mediated amplification of the dipolar coupling.
#
# Companion code for:
#   "Mie-Enhanced Dipolar Coupling in Plasmonic Ag/C Nanoparticle Networks"
#   F. C. Cubillos-Morales, J. A. Menchaca, M. Quijano, H. Riascos,
#   J. S. Duque
#
# Python >= 3.9   |   numpy >= 1.24   |   scipy >= 1.10   |   matplotlib >= 3.7
#
# Usage
# -----
#   python agc_kuramoto_network.py                        # N = 10 000 (default)
#   python agc_kuramoto_network.py --n-total 100000       # larger network
#   python agc_kuramoto_network.py --n-total 1000000 \
#          --steps 1000 --no-figure                       # 1 M NPs, data only
#   python agc_kuramoto_network.py --super-critical       # above percolation threshold
#
# Outputs  (all written to --out-dir, default = agc_output/)
# -------
#   agc_figure.{png,pdf}    four-panel publication figure (300 dpi)
#   agc_data.npz            all arrays for independent post-processing
#   agc_summary.txt         human-readable run report
#
# Reproducibility
# ---------------
#   All results are deterministic given the same --seed.
#   Tested: Python 3.11 / numpy 1.26 / scipy 1.12 / matplotlib 3.8
#
# License: MIT
# =============================================================================

from __future__ import annotations

import argparse
import os
import sys
import textwrap
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Physical constants (CODATA 2018, SI units throughout)
# ---------------------------------------------------------------------------
_C0   = 2.99792458e8       # speed of light             [m s^-1]
_HBAR = 1.054571817e-34    # reduced Planck constant    [J s]
_EV   = 1.602176634e-19    # electronvolt               [J]
_EPS0 = 8.8541878128e-12   # vacuum permittivity        [F m^-1]


# =============================================================================
# 1.  CONFIGURATION
# =============================================================================
@dataclass
class Config:
    """
    Single source of truth for every physical and numerical parameter.
    All quantities are in SI units unless the field name carries an explicit
    suffix (``_eV``, ``_fs``, ``_nm``, ``_mW``).

    Physical Density Scaling
    ------------------------
    The simulation box side *L* is derived from the aggregate (cluster) areal
    density so that the local coupling structure is invariant when *N* changes.
    Increasing *N* adds more clusters over a proportionally larger area rather
    than packing more particles into a fixed box.  See ``_density_estimate()``
    for the PLAL-based justification (no SEM/TEM data required).

    Sparse Coupling
    ---------------
    Near-field dipolar coupling decays as r^{-3}, and the Mie amplification
    is already cut at ``r_cut_factor * Lambda_C``.  A KD-tree neighbour search
    stores only the pairs within this cutoff, so memory is O(N <k>) instead of
    O(N^2).  At N = 10^6 the dense-matrix approach would require ~7.4 TiB per
    array; the sparse representation uses a few hundred MB.
    """

    # ---- Composition --------------------------------------------------------
    n_total: int   = 10_000   # Total nanoparticles (Ag + C)
    f_Ag:    float = 0.70     # Ag number fraction (C fraction = 1 - f_Ag)
    R_Ag:    float = 15e-9    # Ag radius [m]  =>  d = 30 nm, fixed
    R_C:     float = 20e-9    # C  radius [m]  =>  d = 40 nm, fixed

    # ---- Silver Drude model -------------------------------------------------
    # From Yang et al. PRB 2015 and Johnson & Christy PRB 1972.
    hbar_wp_eV: float = 8.9    # Plasma energy                     [eV]
    eps_inf:    float = 5.0    # High-frequency dielectric (interband)
    tau_Ag_fs:  float = 17.0   # Bulk Drude relaxation time        [fs]
    v_F:        float = 1.39e6 # Fermi velocity                    [m s^-1]
    A_surf:     float = 0.8    # Surface-scattering coefficient

    # ---- Medium and illumination --------------------------------------------
    n_med:        float = 1.33    # Refractive index of water at 420 nm
    lambda_laser: float = 420e-9  # CW laser wavelength  [m]
    P_laser_mW:   float = 10.0    # Laser power          [mW]
    spot_radius:  float = 1.0e-6  # Gaussian-beam waist  [m]
    spot_cx_frac: float = 0.45    # Spot centre x as fraction of box side
    spot_cy_frac: float = 0.50    # Spot centre y as fraction of box side

    # ---- Mie amplification (amorphous-carbon mediators) --------------------
    # G_mie = |a_1|, the dipolar Mie-coefficient amplitude.
    # Experimentally constrained by G = (A_AgC - A_Ag) / A_C  (UV-Vis).
    G_mie:         float = 12.0   # Mie coefficient amplitude
    Lambda_factor: float = 2.5    # Lambda_C = Lambda_factor * R_C
    R0_mie:        float = 50e-9  # Reference radius for C-strength normalisation

    # ---- Kuramoto-Sakaguchi drive -------------------------------------------
    K_drive:     float = 10.0   # Dimensionless laser-drive strength K_d
    K_dir_scale: float = 25.0   # Global rescaling of the normalised K_dir

    # ---- Physical density (PLAL estimate — no SEM/TEM needed) --------------
    # See ``_density_estimate()`` for justification.
    # Box side L = ceil(sqrt(n_clusters)) * inter_cluster_sep
    # n_clusters  = N_Ag / n_per_cluster
    n_per_cluster:      int   = 100      # Target Ag per aggregate
    cluster_sigma:      float = 0.10e-6  # Aggregate Gaussian spread  [m]
    inter_cluster_sep:  float = 0.85e-6  # Centre-to-centre spacing   [m]
    f_background:       float = 0.15     # Dispersed (non-aggregated) fraction

    # ---- Numerical integration (RK4) ----------------------------------------
    dt:    float = 0.01   # Dimensionless time step
    steps: int   = 4_000  # Total RK4 integration steps

    # ---- Coupling cutoff ----------------------------------------------------
    r_cut_factor: float = 6.0   # r_cut = r_cut_factor * Lambda_C

    # ---- Reproducibility ----------------------------------------------------
    seed: int = 42

    # ---- Derived (populated in __post_init__) --------------------------------
    N_Ag: int = field(init=False, default=0)
    N_C:  int = field(init=False, default=0)

    def __post_init__(self):
        self.N_Ag = int(round(self.n_total * self.f_Ag))
        self.N_C  = self.n_total - self.N_Ag


# =============================================================================
# 2.  DENSITY ESTIMATE  (no microscopy needed)
# =============================================================================
def _density_estimate() -> str:
    return textwrap.dedent("""
    Particle number density estimate from PLAL synthesis parameters.

    System: Nd:YAG laser (1064 nm, 9 ns, 10 Hz), Ag/graphite targets in
    5 mL distilled water.  Pulse energies: 12--40 mJ; ablation times: 10--30 min.

    Ablation productivity for Ag PLAL under these conditions is ~1--10 ug/min
    (Amendola & Meneghetti, Phys.Chem.Chem.Phys. 2009; consistent with the
    absorption intensities in Tables 1-2 of the synthesis report).

    Total ablated mass: 10--300 ug in 5 mL  =>  c ~ 2--60 ug/mL.
    For d = 30 nm Ag (m_NP ~ 1.5e-19 kg):
        n_3D ~ 1e16 -- 4e17 NP/m^3
        mean 3D inter-particle spacing ~ 1.3 -- 4.2 um

    Since the near-field dipolar coupling range is ~100 nm << 1 um, coupling
    is negligible between dispersed particles and is operative only within
    aggregates (clusters), whose internal spacings of a few nm to ~100 nm are
    inferred from the UV-Vis SPR lineshape broadening.

    Modelling strategy
    ------------------
    - Fix the aggregate internal structure: n_per_cluster ~ 70-300 Ag NPs,
      Gaussian spread sigma ~ 80-150 nm.
    - Set inter-cluster spacing to ~0.85-1.6 um (centre of estimated range).
    - Let the box side L = ceil(sqrt(n_clusters)) * inter_cluster_sep, so
      increasing N adds more clusters over more area rather than overfilling
      a fixed box.  This keeps the coupling statistics invariant in N.
    """).strip()


# =============================================================================
# 3.  DRUDE-LORENTZ PHYSICS
# =============================================================================
class Physics:
    """Drude-Lorentz polarisability and Sakaguchi frustration phase for Ag in water."""

    def __init__(self, cfg: Config):
        self.cfg    = cfg
        self.eps_m  = cfg.n_med ** 2
        self.omega_p = cfg.hbar_wp_eV * _EV / _HBAR
        self.gamma0  = 1.0 / (cfg.tau_Ag_fs * 1e-15)
        self.omega_L = 2 * np.pi * _C0 / cfg.lambda_laser
        # Frohlich LSPR frequency in the medium
        self.omega_0 = self.omega_p / np.sqrt(cfg.eps_inf + 2 * self.eps_m)
        self.lambda_0 = 2 * np.pi * _C0 / self.omega_0

    def gamma_eff(self, R: float) -> float:
        """Size-corrected Drude damping (surface-scattering term)."""
        return self.gamma0 + self.cfg.A_surf * self.cfg.v_F / R

    def omega_LSPR(self, R: float) -> float:
        """Size-corrected LSPR frequency (radiation-reaction correction)."""
        shift = max(1.0 - 0.5 * (2 * np.pi * R / self.lambda_0) ** 2, 0.85)
        return self.omega_0 * shift

    def alpha(self, R: float) -> complex:
        """Complex dipolar polarisability in the Drude model."""
        g   = self.gamma_eff(R)
        eps = (self.cfg.eps_inf
               - self.omega_p ** 2 / (self.omega_L ** 2 + 1j * g * self.omega_L))
        return (4 * np.pi * _EPS0 * self.eps_m * R ** 3
                * (eps - self.eps_m) / (eps + 2 * self.eps_m))

    def frustration_phase(self, R: float) -> float:
        """
        Sakaguchi frustration phase delta = pi/2 - Delta_delta,
        where Delta_delta = 2 |Delta_omega| / gamma (near-resonance limit).
        """
        w0 = self.omega_LSPR(R)
        g  = self.gamma_eff(R)
        Dd = min(2.0 * abs(w0 - self.omega_L) / g, 1.2)
        return np.pi / 2.0 - Dd

    def print_summary(self) -> None:
        cfg   = self.cfg
        delta = self.frustration_phase(cfg.R_Ag)
        I0    = cfg.P_laser_mW * 1e-3 / (np.pi * cfg.spot_radius ** 2)
        E0    = np.sqrt(2 * I0 / (_C0 * _EPS0 * cfg.n_med))
        print(f"  Ag Drude: hbar*wp = {cfg.hbar_wp_eV} eV,  "
              f"tau = {cfg.tau_Ag_fs} fs,  eps_inf = {cfg.eps_inf}")
        print(f"  lambda_LSPR  = {self.lambda_0*1e9:.1f} nm  "
              f"(Frohlich in H2O, n = {cfg.n_med})")
        print(f"  lambda_laser = {cfg.lambda_laser*1e9:.0f} nm  "
              f"(detuning = {(self.omega_L - self.omega_0)*1e-12:.1f} Trad/s)")
        print(f"  delta = {np.degrees(delta):.2f} deg,  "
              f"Delta_delta = {90 - np.degrees(delta):.2f} deg")
        print(f"  I_laser = {I0:.3e} W/m^2,  E0 = {E0:.3e} V/m")
        print(f"  |alpha(R_Ag)| = {abs(self.alpha(cfg.R_Ag)):.4e}  C m^2/V")


# =============================================================================
# 4.  GEOMETRY  (box scales linearly with N)
# =============================================================================
def build_geometry(cfg: Config,
                   rng: np.random.Generator,
                   ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Place Ag and C nanoparticles in a physically motivated spatial distribution.

    The number of clusters n_clusters = N_Ag / n_per_cluster.
    The box side L is set so that clusters sit on a ~square lattice with the
    prescribed inter_cluster_sep, keeping the coupling statistics invariant
    as N scales.

    Returns
    -------
    pos_Ag  : (N_Ag, 2)  array of Ag positions  [m]
    pos_C   : (N_C,  2)  array of C  positions  [m]
    box     : float      box side length         [m]
    centers : (n_cl, 2)  aggregate centre positions [m]
    """
    n_cl = max(2, int(round(cfg.N_Ag / cfg.n_per_cluster)))
    box  = int(np.ceil(np.sqrt(n_cl))) * cfg.inter_cluster_sep

    # cluster centres: random, away from box edges by cluster_sigma
    margin  = cfg.cluster_sigma
    centers = rng.uniform(margin, box - margin, size=(n_cl, 2))

    def place(N: int, sigma_base: float) -> np.ndarray:
        n_bg   = int(N * cfg.f_background)
        n_cl_p = N - n_bg
        counts = rng.multinomial(n_cl_p, np.ones(n_cl) / n_cl)
        parts  = []
        for c in range(n_cl):
            # mild per-cluster size variation (factor 0.6-1.0)
            s = sigma_base * (0.6 + 0.4 * rng.random())
            parts.append(centers[c] + rng.normal(0, s, size=(counts[c], 2)))
        pos_cl = np.vstack(parts) if parts else np.empty((0, 2))
        pos_bg = rng.uniform(0, box, size=(n_bg, 2))
        return np.clip(np.vstack([pos_cl, pos_bg]), 0, box)

    pos_Ag = place(cfg.N_Ag, cfg.cluster_sigma)
    pos_C  = place(cfg.N_C,  cfg.cluster_sigma * 1.3)   # slightly wider C spread
    return pos_Ag, pos_C, box, centers


# =============================================================================
# 5.  SPARSE COUPLING MATRIX  K_amp_ij
# =============================================================================
def build_coupling(cfg:    Config,
                   phys:   Physics,
                   pos_Ag: np.ndarray,
                   pos_C:  np.ndarray,
                   ) -> tuple[tuple, object, dict]:
    """
    Build the Mie-amplified coupling as a sparse edge list and a CSR matrix.

    Eq. (2) from the manuscript:
        K_amp_ij = K_dir_ij * [1 + G * sum_c A_ic * A_jc]
    where
        K_dir_ij  = |alpha|^2 / (4 pi eps0 eps_m r_ij^3)    (normalised)
        A_ic      = (R_C/R0)^3 * exp(-d_ic / (2 Lambda_C))

    Only pairs (i, j) within r_cut = r_cut_factor * Lambda_C are retained.
    Memory and time are O(N <k>); no N x N matrix is ever formed.

    """
    from scipy.sparse import csr_matrix as _csr

    N     = cfg.N_Ag
    Lam   = cfg.Lambda_factor * cfg.R_C
    r_cut = cfg.r_cut_factor  * Lam
    alph  = phys.alpha(cfg.R_Ag)

    # --- Ag-Ag neighbour pairs (KD-tree) -------------------------------------
    tree_Ag   = cKDTree(pos_Ag)
    raw_pairs = tree_Ag.query_pairs(r_cut, output_type='ndarray')
    if len(raw_pairs) == 0:
        raise RuntimeError(
            "No Ag-Ag pairs within the coupling cutoff.  "
            "Consider increasing r_cut_factor or cluster density.")
    # int32 saves 50 % vs int64 for index arrays (pairs can be up to N-1 < 2^31)
    ei = np.ascontiguousarray(raw_pairs[:, 0], dtype=np.int32)
    ej = np.ascontiguousarray(raw_pairs[:, 1], dtype=np.int32)
    del raw_pairs

    dv    = pos_Ag[ei] - pos_Ag[ej]
    d     = np.maximum(np.hypot(dv[:, 0], dv[:, 1]), 5e-9)
    del dv
    K_r   = np.abs(alph) ** 2 / (4 * np.pi * _EPS0 * phys.eps_m * d ** 3)
    del d
    Km    = K_r.max()
    K_dir = ((K_r / Km if Km > 0 else K_r) * cfg.K_dir_scale).astype(np.float32)
    del K_r

    # --- Ag-C adjacency matrix A_ic (Fix 1: pre-allocated numpy arrays) ------
    tree_C = cKDTree(pos_C)
    st_C   = (cfg.R_C / cfg.R0_mie) ** 3

    # Estimate total non-zeros to pre-allocate (sample 500 Ag particles)
    _samp_nb  = tree_C.query_ball_point(pos_Ag[:500], r_cut)
    _avg_nb   = max(1.0, float(np.mean([len(x) for x in _samp_nb])))
    _total_est = int(_avg_nb * N * 1.15)    # 15 % headroom

    # Pre-allocate (int32 + int32 + float32 = 12 bytes / entry, vs ~36 in lists)
    _rows = np.empty(_total_est, dtype=np.int32)
    _cols = np.empty(_total_est, dtype=np.int32)
    _vals = np.empty(_total_est, dtype=np.float32)
    ptr   = 0
    for a, nb in enumerate(tree_C.query_ball_point(pos_Ag, r_cut)):
        if not nb:
            continue
        cidx = np.asarray(nb, dtype=np.int32)
        dac  = np.hypot(pos_C[cidx, 0] - pos_Ag[a, 0],
                        pos_C[cidx, 1] - pos_Ag[a, 1])
        w    = (st_C * np.exp(-dac / (2.0 * Lam))).astype(np.float32)
        n    = len(cidx)
        if ptr + n > len(_rows):          # rare: grow if estimate was low
            extra = max(n, int(0.1 * len(_rows)))
            _rows = np.concatenate([_rows, np.empty(extra, dtype=np.int32)])
            _cols = np.concatenate([_cols, np.empty(extra, dtype=np.int32)])
            _vals = np.concatenate([_vals, np.empty(extra, dtype=np.float32)])
        _rows[ptr:ptr + n] = a
        _cols[ptr:ptr + n] = cidx
        _vals[ptr:ptr + n] = w
        ptr += n

    A_mat = _csr((_vals[:ptr], (_rows[:ptr], _cols[:ptr])),
                 shape=(N, cfg.N_C), dtype=np.float32)
    del _rows, _cols, _vals


    CHUNK_AMP = 80_000
    amp_e = np.zeros(len(ei), dtype=np.float32)
    for start in range(0, len(ei), CHUNK_AMP):
        sl = slice(start, start + CHUNK_AMP)
        amp_e[sl] = np.asarray(
            A_mat[ei[sl]].multiply(A_mat[ej[sl]]).sum(axis=1)
        ).ravel()
    del A_mat

    K_amp = (K_dir * (1.0 + np.float32(cfg.G_mie) * amp_e)).astype(np.float32)

    # Symmetric CSR matrix (both orientations, float32)
    ii    = np.concatenate([ei, ej])
    jj    = np.concatenate([ej, ei])
    kk    = np.concatenate([K_amp, K_amp])
    K_csr = coo_matrix((kk, (ii, jj)), shape=(N, N)).tocsr()

    _amp1 = 1.0 + float(cfg.G_mie) * float(amp_e.mean())
    _amp_max = 1.0 + float(cfg.G_mie) * float(amp_e.max())
    del amp_e, K_dir

    info = dict(
        n_edges           = len(ei),
        mean_coordination = 2.0 * len(ei) / N,
        mean_amp          = _amp1,
        max_amp           = _amp_max,
        Lambda_C_nm       = Lam * 1e9,
        r_cut_nm          = r_cut * 1e9,
    )
    return (ei, ej, K_amp), K_csr, info


# =============================================================================
# 6.  DYNAMICS  (rotating frame, RK4, O(N <k>) per step)
# =============================================================================
def integrate(cfg:     Config,
              edges:   tuple,
              delta:   float,
              in_spot: np.ndarray,
              rng:     np.random.Generator,
              ) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrate the rotating-frame Kuramoto-Sakaguchi equations by RK4:

        dphi_i/dt = sum_j K_ij sin(phi_j - phi_i - delta)
                    + K_d sin(-phi_i) * [i in laser spot]

    The Sakaguchi coupling is intrinsically asymmetric
    (sin(phi_j - phi_i - delta) != -sin(phi_i - phi_j - delta)),
    so the contribution from node j to i and from i to j are computed
    separately with np.bincount (scatter-add); no N x N matrix is formed.


    """
    ei, ej, K = edges
    N  = cfg.N_Ag
    ph = rng.random(N) * 2 * np.pi

    def _deriv(p: np.ndarray) -> np.ndarray:
        # asymmetric Sakaguchi coupling (float64 accumulation for precision)
        c_ij = K.astype(np.float64) * np.sin(p[ej] - p[ei] - delta)
        c_ji = K.astype(np.float64) * np.sin(p[ei] - p[ej] - delta)
        coup = (np.bincount(ei.astype(np.intp), weights=c_ij, minlength=N)
              + np.bincount(ej.astype(np.intp), weights=c_ji, minlength=N))
        drv          = np.zeros(N)
        drv[in_spot] = cfg.K_drive * np.sin(-p[in_spot])
        return coup + drv

    dt     = cfg.dt
    R_hist = np.empty(cfg.steps)
    for s in range(cfg.steps):
        k1 = _deriv(ph)
        k2 = _deriv(ph + 0.5 * dt * k1)
        k3 = _deriv(ph + 0.5 * dt * k2)
        k4 = _deriv(ph + dt * k3)
        ph     += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        R_hist[s] = float(np.abs(np.mean(np.exp(1j * ph))))

    return ph, R_hist


# =============================================================================
# 7.  OBSERVABLES
# =============================================================================
def compute_observables(cfg:       Config,
                        phases:    np.ndarray,
                        in_spot:   np.ndarray,
                        d_spot:    np.ndarray,
                        K_csr,
                        delta:     float,
                        R_hist:    np.ndarray,
                        n_bins:    int = 30,
                        ) -> dict:
    """
    Compute the four order-parameter observables described in the manuscript.

    R_global  : global mean-field order parameter |<e^{i phi}>|_N
    R_drive   : order parameter restricted to driven (in-spot) nodes — not
                diluted by the incoherent background, so invariant in N
    R_ss      : time-averaged R over the last 50% of the trajectory
    R_of_r    : distance-resolved coherence R(r) from the laser spot centre
    giant_frac: fraction of nodes in the largest active-link cluster —
                the natural percolation order parameter

    Active-link graph
    -----------------
    kappa_ij = K_amp_ij * max(0, cos(phi_j - phi_i - delta))
    An active link carries energy; a broken link (kappa = 0) does not.
    """
    z        = np.exp(1j * phases)
    R_global = float(np.abs(np.mean(z)))
    R_drive  = float(np.abs(np.mean(z[in_spot]))) if in_spot.any() else np.nan
    R_ss     = float(np.mean(R_hist[cfg.steps // 2:]))

    # Distance-resolved R(r)
    r_edges = np.linspace(0, d_spot.max(), n_bins + 1)
    r_bins  = 0.5 * (r_edges[:-1] + r_edges[1:])
    R_of_r  = np.full(n_bins, np.nan)
    for k, (a, b) in enumerate(zip(r_edges[:-1], r_edges[1:])):
        m = (d_spot >= a) & (d_spot < b)
        if m.sum() >= 5:
            R_of_r[k] = float(np.abs(np.mean(z[m])))

    # Active-link graph
    C = K_csr.tocoo()
    theta = phases[C.col] - phases[C.row] - delta
    w     = C.data * np.maximum(0.0, np.cos(theta))
    keep  = w > 1e-14
    kappa = coo_matrix((w[keep], (C.row[keep], C.col[keep])),
                       shape=C.shape).tocsr()
    n_comp, labels = connected_components(kappa, directed=False, connection='weak')
    sizes      = np.bincount(labels)
    giant_frac = float(sizes.max() / cfg.N_Ag)

    return dict(
        R_global   = R_global,
        R_drive    = R_drive,
        R_ss       = R_ss,
        R_of_r     = R_of_r,
        r_bins     = r_bins,
        giant_frac = giant_frac,
        n_components = int(n_comp),
        kappa_csr  = kappa,
        labels     = labels,
    )


# =============================================================================
# 8.  WIDEST-PATH PERCOLATION  (maximum-bottleneck Dijkstra)
# =============================================================================
def find_percolation_path(kappa_csr,
                          source:  int,
                          target:  int,
                          labels:  np.ndarray,
                          ) -> tuple[list[int], float]:
    """
    Find the widest path (maximum bottleneck) from ``source`` to ``target``
    in the active-link graph using a modified Dijkstra algorithm.

    The widest path maximises the *minimum* edge weight along the route —
    this is the physical energy-percolation path with the highest guaranteed
    coupling throughput.

    Algorithm: O((N + E) log N) using a max-heap on current bottleneck width.

    If source and target are disconnected (different graph components), the
    function returns ([], 0.0) and reports the sub-percolating state cleanly
    rather than returning a spurious intra-cluster path.

    Returns
    -------
    path       : ordered list of node indices  ([] if disconnected)
    bottleneck : minimum kappa along the widest path  (0.0 if disconnected)
    """
    import heapq

    # Fast connectivity check
    if labels[source] != labels[target]:
        return [], 0.0

    N       = kappa_csr.shape[0]
    indptr  = kappa_csr.indptr
    indices = kappa_csr.indices
    data    = kappa_csr.data

    width   = np.full(N, -np.inf)
    prev    = np.full(N, -1, dtype=np.int64)
    width[source] = np.inf
    heap    = [(-np.inf, source)]
    visited = np.zeros(N, dtype=bool)

    while heap:
        neg_w, u = heapq.heappop(heap)
        if visited[u]:
            continue
        visited[u] = True
        if u == target:
            break
        for p in range(indptr[u], indptr[u + 1]):
            v   = indices[p]
            cap = min(width[u], data[p])
            if cap > width[v]:
                width[v] = cap
                prev[v]  = u
                heapq.heappush(heap, (-cap, v))

    if width[target] <= 0 or not np.isfinite(width[target]):
        return [], 0.0

    path = []
    u    = target
    while u != -1:
        path.append(int(u))
        u = int(prev[u])
    return path[::-1], float(width[target])


def _pick_source_target(cfg:      Config,
                        pos_Ag:   np.ndarray,
                        d_spot:   np.ndarray,
                        in_spot:  np.ndarray,
                        ) -> tuple[int, int]:
    """
    Source: the in-spot Ag NP closest to the laser-spot boundary.
    Target: the Ag NP farthest from the spot centre (deepest outside).
    """
    if in_spot.any():
        d_bnd        = np.abs(d_spot - cfg.spot_radius)
        d_bnd_masked = np.where(in_spot, d_bnd, np.inf)
        source       = int(np.argmin(d_bnd_masked))
    else:
        source = 0

    d_out  = np.where(in_spot, -np.inf, d_spot)
    target = int(np.argmax(d_out))
    return source, target


# =============================================================================
# 9.  FOUR-PANEL FIGURE
# =============================================================================
def make_figure(cfg:           Config,
                phys:          Physics,
                pos_Ag:        np.ndarray,
                pos_C:         np.ndarray,
                box:           float,
                in_spot:       np.ndarray,
                spot_center:   np.ndarray,
                phases:        np.ndarray,
                R_hist:        np.ndarray,
                obs:           dict,
                path:          list[int],
                bottleneck:    float,
                cinfo:         dict,
                out_prefix:    str,
                ) -> None:
    """
    Four-panel publication figure:
      (a)  Network spatial map coloured by steady-state oscillator phase.
      (b)  Synchronization dynamics R(t) with all order-parameter observables.
      (c)  Distance-resolved coherence R(r) from the laser spot.
      (d)  Active-link cluster map and widest percolation path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import hsv_to_rgb
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        'font.family':      'serif',
        'font.serif':       ['DejaVu Serif'],
        'mathtext.fontset': 'cm',
        'font.size':        10,
        'axes.labelsize':   11,
        'axes.titlesize':   11,
        'figure.dpi':       150,
        'savefig.dpi':      300,
        'savefig.bbox':     'tight',
        'figure.facecolor': 'white',
        'axes.facecolor':   'white',
        'savefig.facecolor':'white',
    })

    fig = plt.figure(figsize=(16, 12), facecolor='white')
    gs  = GridSpec(2, 2, figure=fig,
                   hspace=0.40, wspace=0.32,
                   left=0.07, right=0.97, top=0.95, bottom=0.07)
    ax_a = fig.add_subplot(gs[0, 0])   # (a) network
    ax_b = fig.add_subplot(gs[0, 1])   # (b) dynamics
    ax_c = fig.add_subplot(gs[1, 0])   # (c) R(r)
    ax_d = fig.add_subplot(gs[1, 1])   # (d) percolation

    um      = 1e6                       # m -> um
    sc_x    = spot_center[0] * um
    sc_y    = spot_center[1] * um
    delta   = phys.frustration_phase(cfg.R_Ag)
    delta_d = np.degrees(delta)

    # -----------------------------------------------------------------------
    # (a)  Network — spatial map
    # -----------------------------------------------------------------------
    # C NPs: halos + markers (subsampled for large N)
    sC = max(1, cfg.N_C // 3000)
    Lh = cinfo['Lambda_C_nm'] / 1000.0   # Lambda_C in um
    for xc, yc in zip(pos_C[::sC, 0]*um, pos_C[::sC, 1]*um):
        ax_a.add_patch(plt.Circle((xc, yc), Lh, color='#8b5cf6',
                                   alpha=0.055, fill=True, zorder=1))
    ax_a.scatter(pos_C[::sC, 0]*um, pos_C[::sC, 1]*um, s=8, c='#9ca3af',
                 marker='h', alpha=0.50, edgecolors='none', zorder=2,
                 label=f'C NP ($d$={cfg.R_C*2e9:.0f} nm, Mie mediator)')

    # Laser spot
    ax_a.add_patch(plt.Circle((sc_x, sc_y), cfg.spot_radius*um,
                               color='#fbbf24', alpha=0.13, zorder=1))
    ax_a.add_patch(plt.Circle((sc_x, sc_y), cfg.spot_radius*um,
                               color='#d97706', fill=False, lw=2.0, zorder=3))
    ax_a.text(sc_x, sc_y + cfg.spot_radius*um*1.08,
              f'Laser ($r={cfg.spot_radius*1e6:.1f} \u03bcm, '
              f'$P={cfg.P_laser_mW:.0f}$ mW)',
              ha='center', va='bottom', fontsize=7.5,
              color='#92400e', fontweight='bold')

    # Ag NPs coloured by phase (subsampled for large N)
    sA   = max(1, cfg.N_Ag // 8000)
    hue  = (phases % (2*np.pi)) / (2*np.pi)
    rgb  = hsv_to_rgb(np.stack([hue, np.full(cfg.N_Ag, 0.9),
                                np.full(cfg.N_Ag, 0.85)], axis=-1))
    ax_a.scatter(pos_Ag[::sA, 0]*um, pos_Ag[::sA, 1]*um, s=10,
                 c=rgb[::sA], alpha=0.92, edgecolors='#444',
                 linewidths=0.05, zorder=5,
                 label=f'Ag NP ($d$={cfg.R_Ag*2e9:.0f} nm)')

    # Driven nodes (ring markers)
    drv_idx = np.where(in_spot)[0][::max(1, in_spot.sum() // 1000)]
    ax_a.scatter(pos_Ag[drv_idx, 0]*um, pos_Ag[drv_idx, 1]*um,
                 s=22, facecolors='none', edgecolors='#d97706',
                 linewidths=0.6, zorder=6, alpha=0.45)

    # Widest percolation path
    if len(path) > 1:
        xy = pos_Ag[path]*um
        ax_a.plot(xy[:, 0], xy[:, 1], '-', color='#dc2626', lw=1.9,
                  alpha=0.88, zorder=8,
                  label=(f'Widest path '
                         f'($\\kappa_{{\\min}}={bottleneck:.2e}$)'))
        ax_a.scatter(*xy[0],  s=80,  marker='*', c='#dc2626',
                     edgecolors='#7f1d1d', zorder=9)
        ax_a.scatter(*xy[-1], s=60,  marker='D', c='#dc2626',
                     edgecolors='#7f1d1d', zorder=9)

    sm = plt.cm.ScalarMappable(cmap='hsv', norm=plt.Normalize(0, 360))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax_a, fraction=0.036, pad=0.02)
    cb.set_label(r'Phase $\varphi_i$ (deg)', fontsize=9)
    cb.ax.tick_params(labelsize=7)
    ax_a.set_xlabel(r'$x$ ($\mu$m)')
    ax_a.set_ylabel(r'$y$ ($\mu$m)')
    ax_a.set_title('(a) Ag/C network — steady-state phases', fontweight='bold')
    ax_a.legend(loc='upper right', fontsize=7.5, framealpha=0.9)
    ax_a.text(0.5, -0.09,
              (fr'$N={cfg.n_total}$ ({cfg.N_Ag} Ag + {cfg.N_C} C),  '
               fr'box = {box*um:.1f} \u03bcm,  '
               fr'$\langle k\rangle = {cinfo["mean_coordination"]:.1f}$,  '
               fr'$G = {cfg.G_mie:.0f}$,  '
               fr'driven = {int(in_spot.sum())} ({100*in_spot.mean():.0f}%)'),
              transform=ax_a.transAxes, ha='center', fontsize=8, color='#555')

    # -----------------------------------------------------------------------
    # (b)  Synchronization dynamics
    # -----------------------------------------------------------------------
    t_arr = np.arange(cfg.steps) * cfg.dt
    ax_b.plot(t_arr, R_hist, color='#06b6d4', lw=0.5, alpha=0.35,
              label=r'$R(t)$ instantaneous')
    win  = max(5, cfg.steps // 100)
    Rsm  = np.convolve(R_hist, np.ones(win)/win, mode='valid')
    t_sm = t_arr[win//2: win//2 + len(Rsm)]
    ax_b.plot(t_sm, Rsm, color='#059669', lw=2.2,
              label=r'$\langle R\rangle$ moving avg.')
    ax_b.axhline(obs['R_ss'],    color='#ea580c', ls='--', lw=1.5,
                 label=rf"$\langle R\rangle_{{ss}} = {obs['R_ss']:.3f}$")
    ax_b.axhline(obs['R_drive'], color='#7c3aed', ls=':',  lw=1.8,
                 label=rf"$R_{{\rm drive}} = {obs['R_drive']:.3f}$")
    ax_b.axhline(obs['giant_frac'], color='#0ea5e9', ls='-.', lw=1.5,
                 label=rf"giant cluster $= {obs['giant_frac']:.3f}$")

    t_tr = cfg.steps * cfg.dt * 0.25
    t_end = cfg.steps * cfg.dt
    ax_b.axvspan(0,   t_tr,  alpha=0.05, color='#fbbf24')
    ax_b.axvspan(t_tr, t_end, alpha=0.04, color='#86efac')
    ax_b.text(t_tr*0.50, 0.98, 'Transient',   fontsize=8.5, color='#92400e',
              ha='center', va='top', transform=ax_b.get_xaxis_transform())
    ax_b.text((t_tr+t_end)*0.50, 0.98, 'Steady state', fontsize=8.5,
              color='#166534', ha='center', va='top',
              transform=ax_b.get_xaxis_transform())

    ax_b.text(0.03, 0.50,
              (r'$K^{\rm dir}_{\rm scale}=' + f'{cfg.K_dir_scale:.0f}' + r'$,  '
               r'$K_d=' + f'{cfg.K_drive:.0f}' + r'$,  '
               r'$G=' + f'{cfg.G_mie:.0f}' + r'$' + '\n'
               r'$\delta=' + f'{delta_d:.1f}' + r'^{\circ}$,  '
               r'$\Delta\delta=' + f'{90-delta_d:.1f}' + r'^{\circ}$' + '\n'
               r'RK4,  $\delta t=' + f'{cfg.dt}' + r'$,  '
               r'$N_{\rm steps}=' + f'{cfg.steps}' + r'$'),
              transform=ax_b.transAxes, fontsize=8.5, va='center',
              bbox=dict(boxstyle='round,pad=0.35', facecolor='#eff6ff',
                        edgecolor='#93c5fd', alpha=0.9))

    ax_b.set_xlabel('Time (a.u.)')
    ax_b.set_ylabel('Order parameters')
    ax_b.set_xlim(0, t_end)
    ax_b.set_ylim(0, 1.05)
    ax_b.set_title('(b) Synchronization dynamics', fontweight='bold')
    ax_b.legend(loc='upper right', fontsize=8.5, framealpha=0.92)
    ax_b.grid(True, alpha=0.15)
    for sp in ax_b.spines.values():
        sp.set_color('#aaa');  sp.set_linewidth(0.6)

    # -----------------------------------------------------------------------
    # (c)  Distance-resolved coherence R(r)
    # -----------------------------------------------------------------------
    g = np.isfinite(obs['R_of_r'])
    r_um = obs['r_bins'] * um
    ax_c.fill_between(r_um[g], obs['R_of_r'][g], alpha=0.12, color='#1e3a5f')
    ax_c.plot(r_um[g], obs['R_of_r'][g], 'o-', color='#1e3a5f',
              ms=4, lw=1.6, label=r'$R(r)$')
    ax_c.axvline(cfg.spot_radius*um, color='#d97706', ls='--', lw=1.6,
                 label=rf'spot edge ${cfg.spot_radius*1e6:.1f}\ \mu$m')
    ax_c.axhline(obs['R_ss'], color='#ea580c', ls='--', lw=1.0, alpha=0.7,
                 label=rf"$\langle R\rangle_{{ss}}={obs['R_ss']:.3f}$")
    ax_c.set_xlabel(r'Distance from spot centre ($\mu$m)')
    ax_c.set_ylabel(r'Local coherence $R(r)$')
    ax_c.set_title('(c) Coherence decay from the laser spot', fontweight='bold')
    ax_c.set_ylim(0, 1.05)
    ax_c.legend(fontsize=9, framealpha=0.9)
    ax_c.grid(True, alpha=0.15)
    ax_c.text(0.97, 0.97,
              (f'$N_{{\\rm comp}} = {obs["n_components"]}$\n'
               f'active-link components'),
              transform=ax_c.transAxes, ha='right', va='top', fontsize=8.5,
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#f9fafb',
                        edgecolor='#d1d5db', alpha=0.9))
    for sp in ax_c.spines.values():
        sp.set_color('#aaa');  sp.set_linewidth(0.6)

    # -----------------------------------------------------------------------
    # (d)  Active-link cluster map
    # -----------------------------------------------------------------------
    labels_obs = obs['labels']
    giant_id   = int(np.argmax(np.bincount(labels_obs)))
    is_giant   = labels_obs == giant_id
    sD = max(1, cfg.N_Ag // 6000)
    ax_d.scatter(pos_Ag[::sD, 0]*um, pos_Ag[::sD, 1]*um, s=6,
                 c=np.where(is_giant[::sD], '#0ea5e9', '#d1d5db'),
                 alpha=0.72, edgecolors='none', zorder=2)

    if len(path) > 1:
        xy = pos_Ag[path]*um
        ax_d.plot(xy[:, 0], xy[:, 1], '-', color='#dc2626', lw=2.0,
                  alpha=0.90, zorder=5)
        ax_d.scatter(*xy[0],  s=80,  marker='*', c='#dc2626',
                     edgecolors='#7f1d1d', zorder=6)
        ax_d.scatter(*xy[-1], s=60,  marker='D', c='#dc2626',
                     edgecolors='#7f1d1d', zorder=6)

    ax_d.add_patch(plt.Circle((sc_x, sc_y), cfg.spot_radius*um,
                               color='#d97706', fill=False, lw=1.5, ls='--'))

    leg_els = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#0ea5e9',
               markersize=7,
               label=(f'Giant cluster '
                      f'({obs["giant_frac"]:.2f} of nodes)')),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#d1d5db',
               markersize=7, label='Other nodes'),
    ]
    if len(path) > 1:
        leg_els.append(
            Line2D([0], [0], color='#dc2626', lw=2,
                   label=f'Widest path ({len(path)} nodes,  '
                         f'$\\kappa_{{\\min}}={bottleneck:.2e}$)'))
    ax_d.legend(handles=leg_els, fontsize=8, framealpha=0.92, loc='upper right')
    ax_d.set_xlabel(r'$x$ ($\mu$m)')
    ax_d.set_ylabel(r'$y$ ($\mu$m)')
    ax_d.set_title('(d) Active-link percolation structure', fontweight='bold')
    for sp in ax_d.spines.values():
        sp.set_color('#aaa');  sp.set_linewidth(0.6)

    # -----------------------------------------------------------------------
    fig.savefig(f'{out_prefix}.png')
    fig.savefig(f'{out_prefix}.pdf')
    plt.close(fig)
    print(f"  Saved: {out_prefix}.png / .pdf")


# =============================================================================
# 10.  SUMMARY REPORT
# =============================================================================
def write_summary(cfg:    Config,
                  phys:   Physics,
                  cinfo:  dict,
                  obs:    dict,
                  path:   list,
                  bneck:  float,
                  elapsed: float,
                  path_out: str,
                  ) -> None:
    delta_d = np.degrees(phys.frustration_phase(cfg.R_Ag))
    lines = [
        "=" * 70,
        "  agc_kuramoto_network.py — run summary",
        "=" * 70,
        "",
        "PHYSICAL PARAMETERS",
        f"  N_total         = {cfg.n_total}  ({cfg.N_Ag} Ag + {cfg.N_C} C)",
        f"  R_Ag            = {cfg.R_Ag*1e9:.1f} nm  (d = {cfg.R_Ag*2e9:.1f} nm, fixed)",
        f"  R_C             = {cfg.R_C*1e9:.1f} nm  (d = {cfg.R_C*2e9:.1f} nm, fixed)",
        f"  lambda_LSPR     = {phys.lambda_0*1e9:.1f} nm  (Frohlich, H2O n={cfg.n_med})",
        f"  lambda_laser    = {cfg.lambda_laser*1e9:.0f} nm",
        f"  delta           = {delta_d:.3f} deg",
        f"  Delta_delta     = {90 - delta_d:.3f} deg",
        f"  G_mie           = {cfg.G_mie:.1f}",
        f"  Lambda_C        = {cinfo['Lambda_C_nm']:.1f} nm  "
        f"(= {cfg.Lambda_factor:.1f} R_C)",
        f"  r_cut           = {cinfo['r_cut_nm']:.1f} nm",
        "",
        "NETWORK STATISTICS",
        f"  N_edges         = {cinfo['n_edges']}",
        f"  <k>             = {cinfo['mean_coordination']:.3f}",
        f"  mean Mie amp    = {cinfo['mean_amp']:.4f} x",
        f"  max  Mie amp    = {cinfo['max_amp']:.4f} x",
        "",
        "DENSITY ESTIMATE (PLAL, no SEM/TEM)",
        f"  n_per_cluster   = {cfg.n_per_cluster}",
        f"  cluster_sigma   = {cfg.cluster_sigma*1e9:.0f} nm",
        f"  inter-cluster   = {cfg.inter_cluster_sep*1e6:.2f} um",
        "",
        "SYNCHRONIZATION OBSERVABLES",
        f"  R_global (ss)   = {obs['R_ss']:.6f}",
        f"  R_drive         = {obs['R_drive']:.6f}",
        f"  giant_frac      = {obs['giant_frac']:.6f}",
        f"  n_components    = {obs['n_components']}",
        "",
        "PERCOLATION",
        f"  path length     = {len(path)} nodes",
        f"  bottleneck kappa= {bneck:.6e}",
        f"  connected?      = {'YES' if len(path) > 1 else 'NO (sub-percolating)'}",
        "",
        "NUMERICS",
        f"  integrator      = RK4",
        f"  dt              = {cfg.dt}",
        f"  steps           = {cfg.steps}",
        f"  seed            = {cfg.seed}",
        f"  elapsed         = {elapsed:.1f} s",
        "=" * 70,
    ]
    text = "\n".join(lines)
    print(text)
    with open(path_out, 'w') as fh:
        fh.write(text + "\n")


# =============================================================================
# 11.  MAIN
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""
        Kuramoto-Sakaguchi simulation of energy percolation in hybrid Ag/C
        plasmonic nanoparticle networks (Mie-amplified dipolar coupling).

        Memory scales as O(N * <k>), not O(N^2), so N = 1e6 is feasible.
        At N = 1e5 and --steps 2000 expect ~10-30 min on a single CPU core.
        Use --no-figure for large N to skip matplotlib overhead.
        """))
    ap.add_argument('--n-total',   type=int,   default=10_000,
                    help='Total number of nanoparticles (default: 10000).')
    ap.add_argument('--steps',     type=int,   default=4_000,
                    help='RK4 integration steps (default: 4000).')
    ap.add_argument('--seed',      type=int,   default=42,
                    help='Random seed (default: 42).')
    ap.add_argument('--out-dir',   type=str,   default='agc_output',
                    help='Output directory (default: agc_output/).')
    ap.add_argument('--no-figure', action='store_true',
                    help='Skip figure generation (recommended for N > 5e5).')
    ap.add_argument('--super-critical', action='store_true',
                    help='Use a denser network (smaller inter-cluster spacing) '
                         'to demonstrate the super-percolating regime.')
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    prefix_fig  = os.path.join(args.out_dir, 'agc_figure')
    prefix_npz  = os.path.join(args.out_dir, 'agc_data.npz')
    prefix_txt  = os.path.join(args.out_dir, 'agc_summary.txt')

    # ---- Build configuration ------------------------------------------------
    cfg = Config(n_total=args.n_total, seed=args.seed, steps=args.steps)
    if args.super_critical:
        # Denser regime: clusters closer together => network is above the
        # percolation threshold.  Useful to illustrate a long spanning path.
        cfg.inter_cluster_sep = 0.60e-6
        cfg.r_cut_factor      = 8.0
        cfg.K_dir_scale       = 30.0
        print("  [super-critical mode: inter_cluster_sep = 0.60 um]")

    rng = np.random.default_rng(cfg.seed)

    t0 = time.time()
    print("=" * 70)
    print("  Ag/C Kuramoto-Sakaguchi plasmonic network simulation")
    print("=" * 70)
    print("\nDENSITY ESTIMATE (PLAL, no SEM/TEM)\n" + "-"*40)
    print(_density_estimate())
    print("-"*40)

    # ---- Physics ------------------------------------------------------------
    phys = Physics(cfg)
    phys.print_summary()

    # ---- 1. Geometry --------------------------------------------------------
    print(f"\n[1/5]  Building geometry  (N = {cfg.n_total})...")
    pos_Ag, pos_C, box, _ = build_geometry(cfg, rng)
    n_cl    = int(round(cfg.N_Ag / cfg.n_per_cluster))
    spot_cx = cfg.spot_cx_frac * box
    spot_cy = cfg.spot_cy_frac * box
    sc      = np.array([spot_cx, spot_cy])
    d_spot  = np.hypot(pos_Ag[:, 0] - spot_cx, pos_Ag[:, 1] - spot_cy)
    in_spot = d_spot < cfg.spot_radius
    delta   = phys.frustration_phase(cfg.R_Ag)
    print(f"  box = {box*1e6:.2f} um,  n_clusters = {n_cl}")
    print(f"  driven = {in_spot.sum()} / {cfg.N_Ag} "
          f"({100*in_spot.mean():.1f} %)")

    # ---- 2. Coupling --------------------------------------------------------
    print("\n[2/5]  Building sparse coupling matrix...")
    t1    = time.time()
    edges, K_csr, cinfo = build_coupling(cfg, phys, pos_Ag, pos_C)
    print(f"  done in {time.time()-t1:.1f} s")
    print(f"  N_edges = {cinfo['n_edges']},  "
          f"<k> = {cinfo['mean_coordination']:.2f},  "
          f"mean amp = {cinfo['mean_amp']:.3f}x,  "
          f"max amp = {cinfo['max_amp']:.3f}x")

    # ---- 3. Integration -----------------------------------------------------
    print(f"\n[3/5]  RK4 integration  ({cfg.steps} steps)...")
    t1 = time.time()
    phases, R_hist = integrate(cfg, edges, delta, in_spot, rng)
    print(f"  done in {time.time()-t1:.1f} s")
    print(f"  <R>_ss = {np.mean(R_hist[cfg.steps//2:]):.4f}")

    # ---- 4. Observables -----------------------------------------------------
    print("\n[4/5]  Computing observables and percolation analysis...")
    obs = compute_observables(cfg, phases, in_spot, d_spot,
                              K_csr, delta, R_hist)
    print(f"  R_global = {obs['R_global']:.4f},  "
          f"R_drive = {obs['R_drive']:.4f},  "
          f"giant_frac = {obs['giant_frac']:.4f},  "
          f"n_comp = {obs['n_components']}")

    source, target = _pick_source_target(cfg, pos_Ag, d_spot, in_spot)
    path, bneck    = find_percolation_path(obs['kappa_csr'], source,
                                           target, obs['labels'])
    if path:
        print(f"  Widest path: {len(path)} nodes,  "
              f"bottleneck kappa = {bneck:.3e}")
    else:
        print("  Network is sub-percolating at this density "
              "(source/target disconnected).  Use --super-critical for a "
              "spanning path, or increase inter-cluster density.")

    # ---- 5. Figure ----------------------------------------------------------
    if not args.no_figure:
        print("\n[5/5]  Generating figure...")
        make_figure(cfg, phys, pos_Ag, pos_C, box, in_spot, sc,
                    phases, R_hist, obs, path, bneck, cinfo, prefix_fig)
    else:
        print("\n[5/5]  Figure skipped (--no-figure).")

    # ---- Save arrays --------------------------------------------------------
    print(f"\n  Saving arrays to {prefix_npz}")
    np.savez_compressed(
        prefix_npz,
        # positions [m]
        pos_Ag     = pos_Ag,
        pos_C      = pos_C,
        # dynamics
        phases     = phases,
        R_hist     = R_hist,
        # observables
        R_of_r     = obs['R_of_r'],
        r_bins     = obs['r_bins'],
        # percolation
        path       = np.array(path, dtype=np.int64),
        # sparse edges
        edge_i     = edges[0],
        edge_j     = edges[1],
        K_amp      = edges[2],
        # scalar metadata
        R_ss       = np.float64(obs['R_ss']),
        R_drive    = np.float64(obs['R_drive']),
        giant_frac = np.float64(obs['giant_frac']),
        bottleneck = np.float64(bneck),
        box_m      = np.float64(box),
        delta_deg  = np.float64(np.degrees(delta)),
        N_Ag       = np.int64(cfg.N_Ag),
        N_C        = np.int64(cfg.N_C),
        seed       = np.int64(cfg.seed),
    )

    # ---- Summary report -----------------------------------------------------
    write_summary(cfg, phys, cinfo, obs, path, bneck,
                  time.time()-t0, prefix_txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())