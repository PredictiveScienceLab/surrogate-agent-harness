"""2D Compressible Navier-Stokes (Kelvin-Helmholtz) solver — JAX FVM, vendored
from PDEBench.

Solves the 2D compressible Navier-Stokes equations for (density, velocity_x,
velocity_y, pressure) on (x, y) in [0, 1]^2 with a "KHI" boundary condition
(periodic in x, transmissive in y) and per-trajectory random Kelvin-Helmholtz
initial conditions ("KHs" mode in PDEBench).

System (primitive variables Q = (rho, vx, vy, vz, p), here vz == 0 throughout):
    rho_t + (rho v)_{,i} = 0
    (rho v_i)_t + (rho v_i v_j + p delta_ij)_{,j} = ((eta + visc) rho v_{i,j} +
                                                     ...)_{,j}
    E_t + ((E + p) v_i)_{,i} = ( ... viscous-energy terms ... )_{,i}
with visc = zeta + eta/3 and gamma-law EOS. The z-component vz is identically
zero (1-cell-thick z extent, only used as a placeholder for PDEBench's 3D Q
tensor layout) and is dropped from the returned output.

Numerical scheme:
- Cell-centered finite volume on a 2D grid with 2 ghost cells per side in each
  of (x, y); z has 1 interior cell + 2 ghost cells (slab).
- MUSCL second-order reconstruction with van-Leer limiter, HLLC Riemann flux
  applied directionally (x, then y).
- Two-stage predictor-corrector advection update, then a directionally-split
  sub-stepped explicit viscosity update along x then y (PDEBench's
  directional-split viscosity; the z pass is removed since nz == 1).
- CFL-adaptive dt from the advective sound speed and max viscous dt.
- Initial conditions: per-trajectory random density ratio dk ~ U(1/dkMx, dkMx)
  and integer wave number kk ~ randint(1, kmax). Each KH layer is the standard
  PDEBench KH IC: vx = +/- 1 above/below a sinusoidal interface at y = qLy/2 +
  dl * sin(kx * x), rho = d0_u above / d0_d below, pressure = cs^2 * d0 / gamma
  with cs = 1 / M0. Matches PDEBench's `init_mode_Multi="KHs"` branch.

Source: vendored and reorganized from
https://github.com/pdebench/PDEBench data_gen_NLE/{utils.py,
CompressibleFluid/CFD_multi_Hydra.py} with the .loc[idx].set(...) ->
.at[idx].set(...) typo fix from our fork. The vendored solver was specialised
to the 2D KH case (nz = 1, bc = "KHI", init_mode_Multi = "KHs") and the hydra
/ DictConfig / pmap-across-devices / save_data_HD / logging code paths were
stripped.

LICENSE: The original PDEBench data_gen_NLE/ source is under NEC Laboratories
Europe's academic-only license (ACADEMIC OR NON-PROFIT ORGANIZATION
NONCOMMERCIAL RESEARCH USE ONLY). This file is a derivative work used for
academic research and inherits that license. Author of upstream code:
Makoto Takamoto (NEC Laboratories Europe). Do not redistribute outside
non-commercial research contexts.
"""
from __future__ import annotations

from functools import partial
from math import ceil

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random, vmap


# ---------------------------------------------------------------------------
# Initial-condition generator (vendored from utils.init_multi_HD_KH, vectorised)
# ---------------------------------------------------------------------------
def _init_multi_hd_kh(
    Q,
    xc,
    yc,
    n_samples,
    init_key,
    M0,
    dkMx,
    kmax,
    gamma,
):
    """Per-trajectory random Kelvin-Helmholtz IC.

    Q       : (n_samples, 5, nx+4, ny+4, nz+4) zero tensor, nz = 1.
    Returns : Q populated with KH initial conditions.

    Differences from upstream `init_multi_HD_KH`:
      - The Python-level `for i in range(nx)` slab fill is vectorised via
        `jnp.where` broadcasting, so the JIT trace stays compact at 1024^2.
      - The `assert numbers % jax.device_count() == 0` is dropped (we vmap,
        not pmap-then-vmap).
    """
    nx = xc.shape[0]
    ny = yc.shape[0]
    qLx = (xc[-1] - xc[0]) + (xc[1] - xc[0])
    qLy = (yc[-1] - yc[0]) + (yc[1] - yc[0])

    def _one(dk, kk):
        d0_u = 2.0 / (dk + 1.0)
        d0_d = dk * d0_u
        d0 = 0.5 * (d0_u + d0_d)
        ux = 1.0
        cs = ux / M0
        p0 = cs ** 2 * d0 / gamma
        kx = kk * 2.0 * jnp.pi / qLx
        dl = 5.0e-3 * qLy
        bound = 0.5 * qLy + dl * jnp.sin(kx * xc)  # (nx,)

        # broadcast (nx, ny): vx, dd
        above = yc[None, :] > bound[:, None]  # (nx, ny)
        vx2d = jnp.where(above, ux, -ux)
        dd2d = jnp.where(above, d0_u, d0_d)

        # populate Q for this one trajectory: shape (5, nx+4, ny+4, 1+4)
        q = jnp.zeros((5, nx + 4, ny + 4, 1 + 4))
        q = q.at[0, 2:-2, 2:-2, 2:-2].set(dd2d[:, :, None])
        q = q.at[1, 2:-2, 2:-2, 2:-2].set(vx2d[:, :, None])
        # vy, vz already zero
        q = q.at[4, 2:-2, 2:-2, 2:-2].set(p0)
        return q

    key = random.PRNGKey(init_key)
    key_dk, key_kk = random.split(key)
    dk = random.uniform(
        key_dk, shape=(n_samples,), minval=1.0 / dkMx, maxval=dkMx
    )
    kk = random.randint(
        key_kk, shape=(n_samples,), minval=1, maxval=int(kmax)
    ).astype(jnp.float32)
    return vmap(_one)(dk, kk)


# ---------------------------------------------------------------------------
# Public simulate() API
# ---------------------------------------------------------------------------
def simulate(
    gamma: float = 5.0 / 3.0,
    eta: float = 1.0e-8,
    zeta: float = 1.0e-8,
    init_key: int = 2022,
    n_samples: int = 4,
    nx: int = 1024,
    ny: int = 1024,
    t_final: float = 2.0,
    dt_save: float = 0.1,
    x_left: float = 0.0,
    x_right: float = 1.0,
    y_left: float = 0.0,
    y_right: float = 1.0,
    CFL: float = 0.3,
    p_floor: float = 1.0e-4,
    M0: float = 0.1,
    dkMx: float = 2.0,
    kmax: float = 4.0,
    if_second_order: float = 1.0,
    show_steps: int = 100,
    q_init=None,
) -> dict:
    """Generate `n_samples` trajectories of 2D compressible Navier-Stokes KH.

    Returns
    -------
    dict with keys:
        x : np.ndarray, shape (nx,)
        y : np.ndarray, shape (ny,)
        t : np.ndarray, shape (n_t,)
        u : np.ndarray, shape (n_samples, n_t, nx, ny, 4)
            channel-last layout with channels (density, velocity_x,
            velocity_y, pressure). velocity_z is identically zero in this
            2D KH set-up and is dropped from the output.
    """
    gammi1 = gamma - 1.0
    gamminv1 = 1.0 / gammi1
    gamgamm1inv = gamma * gamminv1
    visc = zeta + eta / 3.0

    dx = (x_right - x_left) / nx
    dy = (y_right - y_left) / ny
    dz = 1.0  # nz = 1 slab; finite placeholder for Courant
    dx_inv = 1.0 / dx
    dy_inv = 1.0 / dy
    dz_inv = 1.0 / dz

    xe = jnp.linspace(x_left, x_right, nx + 1)
    ye = jnp.linspace(y_left, y_right, ny + 1)
    xc = xe[:-1] + 0.5 * dx
    yc = ye[:-1] + 0.5 * dy
    zc = jnp.array([0.0])

    it_tot = ceil(t_final / dt_save) + 1
    tc = jnp.arange(it_tot) * dt_save

    # -----------------------------------------------------------------
    # Boundary conditions: KHI (periodic in x, transmissive in y, slab in z).
    # Vendored from utils.bc_HD(mode="KHI") with the per-trajectory Q shape
    # (5, nx+4, ny+4, nz+4) — operates on a single trajectory (vmapped).
    # -----------------------------------------------------------------
    def bc_HD_khi(u):
        _, Nxp, Nyp, Nzp = u.shape  # Nxp = nx+4, etc.
        Nx, Ny, Nz = Nxp - 2, Nyp - 2, Nzp - 2  # match upstream bc_HD
        # x: periodic
        u = u.at[:, 0:2, 2:-2, 2:-2].set(u[:, Nx - 2: Nx, 2:-2, 2:-2])
        u = u.at[:, Nx: Nx + 2, 2:-2, 2:-2].set(u[:, 2:4, 2:-2, 2:-2])
        # y: transmissive (copy interior into both ghost cells on each side)
        u = u.at[:, 2:-2, 0, 2:-2].set(u[:, 2:-2, 3, 2:-2])
        u = u.at[:, 2:-2, 1, 2:-2].set(u[:, 2:-2, 2, 2:-2])
        u = u.at[:, 2:-2, -2, 2:-2].set(u[:, 2:-2, -3, 2:-2])
        u = u.at[:, 2:-2, -1, 2:-2].set(u[:, 2:-2, -4, 2:-2])
        # z: slab — copy single interior z=2 cell into ghosts on both sides
        u = u.at[:, 2:-2, 2:-2, 0].set(u[:, 2:-2, 2:-2, 3])
        u = u.at[:, 2:-2, 2:-2, 1].set(u[:, 2:-2, 2:-2, 2])
        u = u.at[:, 2:-2, 2:-2, -2].set(u[:, 2:-2, 2:-2, -3])
        u = u.at[:, 2:-2, 2:-2, -1].set(u[:, 2:-2, 2:-2, -4])
        return u

    # -----------------------------------------------------------------
    # Limiter / reconstruction (vendored from utils.limiting_HD).
    # -----------------------------------------------------------------
    def VLlimiter(a, b, c, alpha=2.0):
        return (
            jnp.sign(c)
            * (0.5 + 0.5 * jnp.sign(a * b))
            * jnp.minimum(alpha * jnp.minimum(jnp.abs(a), jnp.abs(b)), jnp.abs(c))
        )

    def limiting_HD(u, if_second_order_):
        _, nx_, _, _ = u.shape
        uL, uR = u, u
        nx_ -= 4

        du_L = u[:, 1: nx_ + 3, :, :] - u[:, 0: nx_ + 2, :, :]
        du_R = u[:, 2: nx_ + 4, :, :] - u[:, 1: nx_ + 3, :, :]
        du_M = (u[:, 2: nx_ + 4, :, :] - u[:, 0: nx_ + 2, :, :]) * 0.5
        gradu = VLlimiter(du_L, du_R, du_M) * if_second_order_
        uL = uL.at[:, 1: nx_ + 3, :, :].set(u[:, 1: nx_ + 3, :, :] - 0.5 * gradu)
        uR = uR.at[:, 1: nx_ + 3, :, :].set(u[:, 1: nx_ + 3, :, :] + 0.5 * gradu)

        uL = jnp.where(uL[0] > 0.0, uL, u)
        uL = jnp.where(uL[4] > 0.0, uL, u)
        uR = jnp.where(uR[0] > 0.0, uR, u)
        uR = jnp.where(uR[4] > 0.0, uR, u)
        return uL, uR

    # -----------------------------------------------------------------
    # HLLC Riemann solver (vendored from utils-side HLLC). The direction
    # is encoded by which primitive index counts as iX/iY/iZ; the caller
    # transposes Q so that the "x" axis of the local solver matches the
    # physical direction of flux being computed.
    # -----------------------------------------------------------------
    @partial(jax.jit, static_argnums=(2,))
    def HLLC(QL, QR, direc):
        iX, iY, iZ = direc + 1, (direc + 1) % 3 + 1, (direc + 2) % 3 + 1
        cfL = jnp.sqrt(gamma * QL[4] / QL[0])
        cfR = jnp.sqrt(gamma * QR[4] / QR[0])
        Sfl = jnp.minimum(QL[iX, 2:-1], QR[iX, 1:-2]) - jnp.maximum(
            cfL[2:-1], cfR[1:-2]
        )
        Sfr = jnp.maximum(QL[iX, 2:-1], QR[iX, 1:-2]) + jnp.maximum(
            cfL[2:-1], cfR[1:-2]
        )

        UL, UR = jnp.zeros_like(QL), jnp.zeros_like(QR)
        UL = UL.at[0].set(QL[0])
        UL = UL.at[iX].set(QL[0] * QL[iX])
        UL = UL.at[iY].set(QL[0] * QL[iY])
        UL = UL.at[iZ].set(QL[0] * QL[iZ])
        UL = UL.at[4].set(
            gamminv1 * QL[4]
            + 0.5 * (UL[iX] * QL[iX] + UL[iY] * QL[iY] + UL[iZ] * QL[iZ])
        )
        UR = UR.at[0].set(QR[0])
        UR = UR.at[iX].set(QR[0] * QR[iX])
        UR = UR.at[iY].set(QR[0] * QR[iY])
        UR = UR.at[iZ].set(QR[0] * QR[iZ])
        UR = UR.at[4].set(
            gamminv1 * QR[4]
            + 0.5 * (UR[iX] * QR[iX] + UR[iY] * QR[iY] + UR[iZ] * QR[iZ])
        )

        Va = (
            (Sfr - QL[iX, 2:-1]) * UL[iX, 2:-1]
            - (Sfl - QR[iX, 1:-2]) * UR[iX, 1:-2]
            - QL[4, 2:-1]
            + QR[4, 1:-2]
        )
        Va /= (Sfr - QL[iX, 2:-1]) * QL[0, 2:-1] - (Sfl - QR[iX, 1:-2]) * QR[0, 1:-2]
        Pa = QR[4, 1:-2] + QR[0, 1:-2] * (Sfl - QR[iX, 1:-2]) * (Va - QR[iX, 1:-2])
        Dal = QR[0, 1:-2] * (Sfl - QR[iX, 1:-2]) / (Sfl - Va)
        Dar = QL[0, 2:-1] * (Sfr - QL[iX, 2:-1]) / (Sfr - Va)

        fL, fR = jnp.zeros_like(QL), jnp.zeros_like(QR)
        fL = fL.at[0].set(UL[iX])
        fL = fL.at[iX].set(UL[iX] * QL[iX] + QL[4])
        fL = fL.at[iY].set(UL[iX] * QL[iY])
        fL = fL.at[iZ].set(UL[iX] * QL[iZ])
        fL = fL.at[4].set((UL[4] + QL[4]) * QL[iX])
        fR = fR.at[0].set(UR[iX])
        fR = fR.at[iX].set(UR[iX] * QR[iX] + QR[4])
        fR = fR.at[iY].set(UR[iX] * QR[iY])
        fR = fR.at[iZ].set(UR[iX] * QR[iZ])
        fR = fR.at[4].set((UR[4] + QR[4]) * QR[iX])

        far, fal = jnp.zeros_like(QL[:, 2:-1]), jnp.zeros_like(QR[:, 1:-2])
        far = far.at[0].set(Dar * Va)
        far = far.at[iX].set(Dar * Va ** 2 + Pa)
        far = far.at[iY].set(Dar * Va * QL[iY, 2:-1])
        far = far.at[iZ].set(Dar * Va * QL[iZ, 2:-1])
        far = far.at[4].set(
            (
                gamgamm1inv * Pa
                + 0.5 * Dar * (Va ** 2 + QL[iY, 2:-1] ** 2 + QL[iZ, 2:-1] ** 2)
            )
            * Va
        )
        fal = fal.at[0].set(Dal * Va)
        fal = fal.at[iX].set(Dal * Va ** 2 + Pa)
        fal = fal.at[iY].set(Dal * Va * QR[iY, 1:-2])
        fal = fal.at[iZ].set(Dal * Va * QR[iZ, 1:-2])
        fal = fal.at[4].set(
            (
                gamgamm1inv * Pa
                + 0.5 * Dal * (Va ** 2 + QR[iY, 1:-2] ** 2 + QR[iZ, 1:-2] ** 2)
            )
            * Va
        )

        f_Riemann = jnp.where(Sfl > 0.0, fR[:, 1:-2], fL[:, 2:-1])
        f_Riemann = jnp.where(Sfl * Va < 0.0, fal, f_Riemann)
        f_Riemann = jnp.where(Sfr * Va < 0.0, far, f_Riemann)
        return f_Riemann

    def flux_x(Q):
        QL, QR = limiting_HD(Q, if_second_order_=if_second_order)
        return HLLC(QL, QR, 0)

    def flux_y(Q):
        _Q = jnp.transpose(Q, (0, 2, 3, 1))  # (y, z, x)
        QL, QR = limiting_HD(_Q, if_second_order_=if_second_order)
        return jnp.transpose(HLLC(QL, QR, 1), (0, 3, 1, 2))

    # -----------------------------------------------------------------
    # Courant numbers (2D, no z-direction wave speed since nz = 1).
    # -----------------------------------------------------------------
    def Courant_HD_2d(u):
        cs = jnp.sqrt(gamma * u[4] / u[0])
        sx = dx / (jnp.max(cs + jnp.abs(u[1])) + 1.0e-8)
        sy = dy / (jnp.max(cs + jnp.abs(u[2])) + 1.0e-8)
        return jnp.min(jnp.array([sx, sy]))

    def Courant_vis_HD_2d():
        visc_max = 4.0 / 3.0 * eta + zeta
        sx = 0.5 * dx ** 2 / (visc_max + 1.0e-8)
        sy = 0.5 * dy ** 2 / (visc_max + 1.0e-8)
        return jnp.min(jnp.array([sx, sy]))

    # -----------------------------------------------------------------
    # Advection update (HLLC + 2nd-order MUSCL) — x and y directions.
    # -----------------------------------------------------------------
    def update_adv(Q, Q_tmp, dt):
        D0 = Q[0]
        Mx = Q[1] * Q[0]
        My = Q[2] * Q[0]
        Mz = Q[3] * Q[0]
        E0 = Q[4] * gamminv1 + 0.5 * (Mx * Q[1] + My * Q[2] + Mz * Q[3])

        D0 = D0[2:-2, 2:-2, 2:-2]
        Mx = Mx[2:-2, 2:-2, 2:-2]
        My = My[2:-2, 2:-2, 2:-2]
        Mz = Mz[2:-2, 2:-2, 2:-2]
        E0 = E0[2:-2, 2:-2, 2:-2]

        fx = flux_x(Q_tmp)
        fy = flux_y(Q_tmp)
        dtdx = dt * dx_inv
        dtdy = dt * dy_inv
        D0 -= (
            dtdx * (fx[0, 1:, 2:-2, 2:-2] - fx[0, :-1, 2:-2, 2:-2])
            + dtdy * (fy[0, 2:-2, 1:, 2:-2] - fy[0, 2:-2, :-1, 2:-2])
        )
        Mx -= (
            dtdx * (fx[1, 1:, 2:-2, 2:-2] - fx[1, :-1, 2:-2, 2:-2])
            + dtdy * (fy[1, 2:-2, 1:, 2:-2] - fy[1, 2:-2, :-1, 2:-2])
        )
        My -= (
            dtdx * (fx[2, 1:, 2:-2, 2:-2] - fx[2, :-1, 2:-2, 2:-2])
            + dtdy * (fy[2, 2:-2, 1:, 2:-2] - fy[2, 2:-2, :-1, 2:-2])
        )
        Mz -= (
            dtdx * (fx[3, 1:, 2:-2, 2:-2] - fx[3, :-1, 2:-2, 2:-2])
            + dtdy * (fy[3, 2:-2, 1:, 2:-2] - fy[3, 2:-2, :-1, 2:-2])
        )
        E0 -= (
            dtdx * (fx[4, 1:, 2:-2, 2:-2] - fx[4, :-1, 2:-2, 2:-2])
            + dtdy * (fy[4, 2:-2, 1:, 2:-2] - fy[4, 2:-2, :-1, 2:-2])
        )

        Q = Q.at[0, 2:-2, 2:-2, 2:-2].set(D0)
        Q = Q.at[1, 2:-2, 2:-2, 2:-2].set(Mx / D0)
        Q = Q.at[2, 2:-2, 2:-2, 2:-2].set(My / D0)
        Q = Q.at[3, 2:-2, 2:-2, 2:-2].set(Mz / D0)
        Q = Q.at[4, 2:-2, 2:-2, 2:-2].set(
            gammi1 * (E0 - 0.5 * (Mx ** 2 + My ** 2 + Mz ** 2) / D0)
        )
        return Q.at[4].set(jnp.where(Q[4] > 1.0e-8, Q[4], p_floor))

    # -----------------------------------------------------------------
    # Viscosity update — x then y (no z pass since nz == 1).
    # Vendored from CFD_Hydra._update_vis_x / _update_vis_y.
    # -----------------------------------------------------------------
    def update_vis_x(Q, dt):
        D0 = Q[0]
        Mx = Q[1] * D0
        My = Q[2] * D0
        Mz = Q[3] * D0
        E0 = Q[4] * gamminv1 + 0.5 * (Mx * Q[1] + My * Q[2] + Mz * Q[3])

        dtdx = dt * dx_inv
        Dm = 0.5 * (D0[2:-1, 2:-2, 2:-2] + D0[1:-2, 2:-2, 2:-2])
        fMx = (
            (eta + visc) * Dm * dx_inv
            * (Q[1, 2:-1, 2:-2, 2:-2] - Q[1, 1:-2, 2:-2, 2:-2])
        )
        fMy = eta * Dm * dx_inv * (Q[2, 2:-1, 2:-2, 2:-2] - Q[2, 1:-2, 2:-2, 2:-2])
        fMz = eta * Dm * dx_inv * (Q[3, 2:-1, 2:-2, 2:-2] - Q[3, 1:-2, 2:-2, 2:-2])
        fE = 0.5 * (eta + visc) * Dm * dx_inv * (
            Q[1, 2:-1, 2:-2, 2:-2] ** 2 - Q[1, 1:-2, 2:-2, 2:-2] ** 2
        ) + 0.5 * eta * Dm * dx_inv * (
            (Q[2, 2:-1, 2:-2, 2:-2] ** 2 - Q[2, 1:-2, 2:-2, 2:-2] ** 2)
            + (Q[3, 2:-1, 2:-2, 2:-2] ** 2 - Q[3, 1:-2, 2:-2, 2:-2] ** 2)
        )

        D0 = D0[2:-2, 2:-2, 2:-2]
        Mx = Mx[2:-2, 2:-2, 2:-2]
        My = My[2:-2, 2:-2, 2:-2]
        Mz = Mz[2:-2, 2:-2, 2:-2]
        E0 = E0[2:-2, 2:-2, 2:-2]

        Mx += dtdx * (fMx[1:, :, :] - fMx[:-1, :, :])
        My += dtdx * (fMy[1:, :, :] - fMy[:-1, :, :])
        Mz += dtdx * (fMz[1:, :, :] - fMz[:-1, :, :])
        E0 += dtdx * (fE[1:, :, :] - fE[:-1, :, :])

        Q = Q.at[1, 2:-2, 2:-2, 2:-2].set(Mx / D0)
        Q = Q.at[2, 2:-2, 2:-2, 2:-2].set(My / D0)
        Q = Q.at[3, 2:-2, 2:-2, 2:-2].set(Mz / D0)
        Q = Q.at[4, 2:-2, 2:-2, 2:-2].set(
            gammi1 * (E0 - 0.5 * (Mx ** 2 + My ** 2 + Mz ** 2) / D0)
        )
        return Q

    def update_vis_y(Q, dt):
        D0 = Q[0]
        Mx = Q[1] * D0
        My = Q[2] * D0
        Mz = Q[3] * D0
        E0 = Q[4] * gamminv1 + 0.5 * (Mx * Q[1] + My * Q[2] + Mz * Q[3])

        dtdy = dt * dy_inv
        Dm = 0.5 * (D0[2:-2, 2:-1, 2:-2] + D0[2:-2, 1:-2, 2:-2])
        fMx = eta * Dm * dy_inv * (Q[1, 2:-2, 2:-1, 2:-2] - Q[1, 2:-2, 1:-2, 2:-2])
        fMy = (
            (eta + visc) * Dm * dy_inv
            * (Q[2, 2:-2, 2:-1, 2:-2] - Q[2, 2:-2, 1:-2, 2:-2])
        )
        fMz = eta * Dm * dy_inv * (Q[3, 2:-2, 2:-1, 2:-2] - Q[3, 2:-2, 1:-2, 2:-2])
        fE = 0.5 * (eta + visc) * Dm * dy_inv * (
            Q[2, 2:-2, 2:-1, 2:-2] ** 2 - Q[2, 2:-2, 1:-2, 2:-2] ** 2
        ) + 0.5 * eta * Dm * dy_inv * (
            (Q[3, 2:-2, 2:-1, 2:-2] ** 2 - Q[3, 2:-2, 1:-2, 2:-2] ** 2)
            + (Q[1, 2:-2, 2:-1, 2:-2] ** 2 - Q[1, 2:-2, 1:-2, 2:-2] ** 2)
        )

        D0 = D0[2:-2, 2:-2, 2:-2]
        Mx = Mx[2:-2, 2:-2, 2:-2]
        My = My[2:-2, 2:-2, 2:-2]
        Mz = Mz[2:-2, 2:-2, 2:-2]
        E0 = E0[2:-2, 2:-2, 2:-2]

        Mx += dtdy * (fMx[:, 1:, :] - fMx[:, :-1, :])
        My += dtdy * (fMy[:, 1:, :] - fMy[:, :-1, :])
        Mz += dtdy * (fMz[:, 1:, :] - fMz[:, :-1, :])
        E0 += dtdy * (fE[:, 1:, :] - fE[:, :-1, :])

        Q = Q.at[1, 2:-2, 2:-2, 2:-2].set(Mx / D0)
        Q = Q.at[2, 2:-2, 2:-2, 2:-2].set(My / D0)
        Q = Q.at[3, 2:-2, 2:-2, 2:-2].set(Mz / D0)
        Q = Q.at[4, 2:-2, 2:-2, 2:-2].set(
            gammi1 * (E0 - 0.5 * (Mx ** 2 + My ** 2 + Mz ** 2) / D0)
        )
        return Q

    def update_vis_sub(carry):
        Q, dt, dt_vis, t_vis = carry
        Q = bc_HD_khi(Q)
        dt_ev = jnp.min(jnp.array([dt, dt_vis, dt - t_vis]))
        Q = update_vis_x(Q, dt_ev)
        Q = update_vis_y(Q, dt_ev)
        t_vis = t_vis + dt_ev
        return Q, dt, dt_vis, t_vis

    # -----------------------------------------------------------------
    # Single integration step (fori-looped show_steps at a time).
    # -----------------------------------------------------------------
    def _pass(carry):
        return carry

    def simulation_fn(i, carry):
        Q, t, dt, steps, tsave = carry
        dt_ = Courant_HD_2d(Q[:, 2:-2, 2:-2, 2:-2]) * CFL
        dt_ = jnp.min(jnp.array([dt_, t_final - t, tsave - t]))

        def _update_step(c):
            Q, dt_ = c
            # predictor step
            Q_tmp = bc_HD_khi(Q)
            Q_tmp = update_adv(Q, Q_tmp, dt_ * 0.5)
            Q_tmp = bc_HD_khi(Q_tmp)
            Q = update_adv(Q, Q_tmp, dt_)
            # sub-stepped viscosity
            dt_vis = Courant_vis_HD_2d() * CFL
            dt_vis = jnp.min(jnp.array([dt_vis, dt_]))
            carry_ = (Q, dt_, dt_vis, 0.0)
            Q, dt_, dt_vis, t_vis = lax.while_loop(
                lambda x: x[1] - x[3] > 1.0e-8, update_vis_sub, carry_
            )
            return Q, dt_

        Q, dt_ = lax.cond(dt_ > 1.0e-8, _update_step, _pass, (Q, dt_))
        t = t + dt_
        steps = steps + 1
        return Q, t, dt_, steps, tsave

    # -----------------------------------------------------------------
    # Per-trajectory evolve: returns (rho, vx, vy, p) stacks over time.
    # -----------------------------------------------------------------
    def _evolve(Q):
        t = 0.0
        tsave = t
        steps = 0
        i_save = 0
        dt = 0.0

        DDD = jnp.zeros([it_tot, nx, ny])
        VVx = jnp.zeros([it_tot, nx, ny])
        VVy = jnp.zeros([it_tot, nx, ny])
        PPP = jnp.zeros([it_tot, nx, ny])
        DDD = DDD.at[0].set(Q[0, 2:-2, 2:-2, 2])  # nz=1 → z-interior is index 2
        VVx = VVx.at[0].set(Q[1, 2:-2, 2:-2, 2])
        VVy = VVy.at[0].set(Q[2, 2:-2, 2:-2, 2])
        PPP = PPP.at[0].set(Q[4, 2:-2, 2:-2, 2])

        def _cond(c):
            return c[0] < t_final

        def _body(carry):
            t, tsave, steps, i_save, dt, Q, DDD, VVx, VVy, PPP = carry

            def _save(c):
                Q, tsave, i_save, DDD, VVx, VVy, PPP = c
                DDD = DDD.at[i_save].set(Q[0, 2:-2, 2:-2, 2])
                VVx = VVx.at[i_save].set(Q[1, 2:-2, 2:-2, 2])
                VVy = VVy.at[i_save].set(Q[2, 2:-2, 2:-2, 2])
                PPP = PPP.at[i_save].set(Q[4, 2:-2, 2:-2, 2])
                return Q, tsave + dt_save, i_save + 1, DDD, VVx, VVy, PPP

            Q, tsave, i_save, DDD, VVx, VVy, PPP = lax.cond(
                t >= tsave, _save, _pass, (Q, tsave, i_save, DDD, VVx, VVy, PPP)
            )

            Q, t, dt, steps, tsave = lax.fori_loop(
                0, show_steps, simulation_fn, (Q, t, dt, steps, tsave)
            )
            return t, tsave, steps, i_save, dt, Q, DDD, VVx, VVy, PPP

        carry = (t, tsave, steps, i_save, dt, Q, DDD, VVx, VVy, PPP)
        t, tsave, steps, i_save, dt, Q, DDD, VVx, VVy, PPP = lax.while_loop(
            _cond, _body, carry
        )
        # final-time write into the last saved slot
        DDD = DDD.at[-1].set(Q[0, 2:-2, 2:-2, 2])
        VVx = VVx.at[-1].set(Q[1, 2:-2, 2:-2, 2])
        VVy = VVy.at[-1].set(Q[2, 2:-2, 2:-2, 2])
        PPP = PPP.at[-1].set(Q[4, 2:-2, 2:-2, 2])
        return DDD, VVx, VVy, PPP, Q

    # -----------------------------------------------------------------
    # Build initial Q tensor (per-traj random KH IC) and run vmapped evolve.
    # If `q_init` is provided (shape matches Q0), use it instead — this lets
    # the Python-level driver resume integration segment-by-segment from a
    # previously-returned q_final.
    # -----------------------------------------------------------------
    if q_init is None:
        Q0 = _init_multi_hd_kh(
            Q=None,
            xc=xc,
            yc=yc,
            n_samples=n_samples,
            init_key=init_key,
            M0=M0,
            dkMx=dkMx,
            kmax=kmax,
            gamma=gamma,
        )
    else:
        Q0 = jnp.asarray(q_init)
    DDD, VVx, VVy, PPP, Q_final = vmap(_evolve)(Q0)
    # stack channels last: (n_samples, n_t, nx, ny, 4) = (rho, vx, vy, p)
    uu = jnp.stack([DDD, VVx, VVy, PPP], axis=-1)

    return {
        "x": np.asarray(xc),
        "y": np.asarray(yc),
        "t": np.asarray(tc),
        "u": np.asarray(uu),
        "q_final": np.asarray(Q_final),
    }

# ============================================================================
# SLURM-array data-gen driver (inlined into a single self-contained file
# because cluster_slurm.py run-workload only auto-uploads the entry-point
# Python file, not its imports). To modify the solver, edit
# `simulator.py` and re-bundle this file via the build helper.
# ============================================================================
import os


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v is not None and v != "" else default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v is not None and v != "" else default


def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v is not None and v != "" else default


def main() -> int:
    import time
    task_id = _env_int("SLURM_ARRAY_TASK_ID", 0)
    chunk_size = _env_int("KH_CHUNK_SIZE", 1)
    base_seed = _env_int("KH_BASE_SEED", 99999)
    nx = _env_int("KH_NX", 1024)
    t_final = _env_float("KH_T_FINAL", 2.0)
    dt_save = _env_float("KH_DT_SAVE", 0.1)
    out_dir = _env_str("KH_OUT_DIR", os.getcwd())

    seed = base_seed + 3 * task_id
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"u_chunk_{task_id:03d}.npy")

    print(
        f"[chunk {task_id}] seed={seed} chunk_size={chunk_size} "
        f"nx={nx} t_final={t_final} dt_save={dt_save} -> {out_path}",
        flush=True,
    )

    if nx < 128:
        print(
            f"WARNING: nx={nx} < 128. KH IC perturbation (5e-3) is sub-grid "
            "at this resolution and the trajectory will not evolve. "
            "Continuing anyway because the caller explicitly set KH_NX.",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Python-driven segmented integration so we get per-frame checkpoints
    # on disk as integration progresses. Each segment advances the
    # simulator by exactly `dt_save` seconds and returns the new field
    # values plus the final Q state, which is fed back as `q_init` to the
    # next segment. If the SLURM wall expires mid-trajectory, the
    # per-frame .npy files on disk are the salvageable progress.
    #
    # Each simulate() call with t_final == dt_save returns u with
    # n_t = ceil(dt_save/dt_save) + 1 = 2 frames: u[:,0] = q_init's
    # primitive vars, u[:,1] = post-segment final Q's primitive vars.
    # ------------------------------------------------------------------
    n_total_frames = int(round(t_final / dt_save)) + 1  # e.g. 21 for (2.0, 0.1)
    n_segments = n_total_frames - 1                      # 20 segments

    # Grids are deterministic from (nx, ny, n_total_frames, dt_save). Write
    # them up-front from task 0 so they exist even if integration later hits
    # the wall — previously they only landed after task 0's last segment.
    if task_id == 0:
        x_grid = ((np.arange(nx) + 0.5) / nx).astype(np.float32)
        y_grid = ((np.arange(nx) + 0.5) / nx).astype(np.float32)
        t_grid = (np.arange(n_total_frames) * dt_save).astype(np.float32)
        np.save(os.path.join(out_dir, "x_grid.npy"), x_grid)
        np.save(os.path.join(out_dir, "y_grid.npy"), y_grid)
        np.save(os.path.join(out_dir, "t_grid.npy"), t_grid)
        print(f"[chunk {task_id}] wrote x_grid/y_grid/t_grid up-front", flush=True)

    def _save_frame(i_frame: int, frame: np.ndarray, elapsed: float) -> None:
        """frame shape: (chunk_size, nx, ny, 4). Atomic write: stage to a
        sibling `.tmp.npy` then rename. `np.save` appends `.npy` if the
        path doesn't end in it, so we include the extension explicitly to
        prevent double-extension surprises."""
        fp = os.path.join(out_dir, f"u_chunk_{task_id:03d}_frame_{i_frame:03d}.npy")
        tmp = fp + ".tmp.npy"
        np.save(tmp, frame)
        os.replace(tmp, fp)
        print(
            f"[chunk {task_id}] frame {i_frame:02d}/{n_total_frames - 1:02d} "
            f"saved (cumulative {elapsed:.1f}s)",
            flush=True,
        )

    t0 = time.time()
    # First segment also builds the IC, so frame 000 is captured from its
    # u[:, 0] slice (the t=0 state matches the IC under q_init=None).
    q_state = None
    chunk_x = chunk_y = chunk_t_first = None
    chunk_frames = np.empty(
        (chunk_size, n_total_frames, nx, nx, 4), dtype=np.float32
    )
    for seg in range(n_segments):
        seg_t0 = time.time()
        out = simulate(
            n_samples=chunk_size,
            nx=nx,
            ny=nx,
            t_final=dt_save,
            dt_save=dt_save,
            init_key=seed,
            q_init=q_state,
        )
        u_seg = np.asarray(out["u"], dtype=np.float32)  # (B, 2, nx, ny, 4)
        if seg == 0:
            chunk_frames[:, 0] = u_seg[:, 0]
            _save_frame(0, chunk_frames[:, 0], time.time() - t0)
            chunk_x = out["x"]
            chunk_y = out["y"]
            chunk_t_first = out["t"]
        chunk_frames[:, seg + 1] = u_seg[:, 1]
        _save_frame(seg + 1, chunk_frames[:, seg + 1], time.time() - t0)
        q_state = out["q_final"]
        print(
            f"[chunk {task_id}] segment {seg + 1}/{n_segments} done in "
            f"{time.time() - seg_t0:.1f}s (cumulative {time.time() - t0:.1f}s)",
            flush=True,
        )

    elapsed = time.time() - t0
    out = {
        "x": chunk_x,
        "y": chunk_y,
        "t": np.arange(n_total_frames) * dt_save,
        "u": chunk_frames,
    }

    u = np.asarray(out["u"]).astype(np.float32)
    print(
        f"[chunk {task_id}] done in {elapsed:.1f}s, u shape {u.shape}, "
        f"rho [{u[..., 0].min():.4f}, {u[..., 0].max():.4f}], "
        f"vy [{u[..., 2].min():.4f}, {u[..., 2].max():.4f}], "
        f"p [{u[..., 3].min():.4f}, {u[..., 3].max():.4f}], "
        f"NaN={bool(np.isnan(u).any())}",
        flush=True,
    )

    if np.isnan(u).any() or np.isinf(u).any():
        print(f"[chunk {task_id}] FAILED: NaN/Inf in output", flush=True)
        return 2
    if not (u[..., 0] > 0).all() or not (u[..., 3] > 0).all():
        print(f"[chunk {task_id}] FAILED: non-positive rho or p", flush=True)
        return 3

    np.save(out_path, u)
    print(f"[chunk {task_id}] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())


# ---------------------------------------------------------------------------
# Concatenation pass (run after all SLURM array tasks complete):
#
#   import glob, numpy as np
#   chunks = sorted(glob.glob("u_chunk_*.npy"))
#   u = np.concatenate([np.load(p) for p in chunks], axis=0)
#   X_test = u[:, :10].astype(np.float32)
#   Y_test = u[:, 10:].astype(np.float32)
#   np.save("X_test.npy", X_test)
#   np.save("Y_test.npy", Y_test)
# ---------------------------------------------------------------------------
