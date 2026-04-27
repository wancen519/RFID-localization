#!/usr/bin/env python3
"""
gimbal_analysis.py  –  Estimate angular acceleration/velocity from sparsely-sampled
accelerometer data taken on an off‑axis sensor mounted to a rotating gimbal.

Usage:
    python gimbal_analysis.py file1.csv [file2.csv ...] [-r 0.10] [--plot]

Arguments:
    CSV files      One or more CSVs that contain columns:
                   RelTimeStr, Phase (optional), Ax (m/s²), Ay (m/s²), Az (m/s²)
Options:
    -r, --radius   Sensor radius [m] from rotation centre (default 0.10 m).
    --plot         Show diagnostic plots for each file.
Outputs:
    • derived_<filename>.csv for every input file, containing:
        t, Ax, Ay, Az, A_mag,
        gx, gy, gz, ax_dyn, ay_dyn, az_dyn,
        a_t, a_r, alpha_est, omega_int, omega_cons
    • If --plot given: four figures per file.

Dependencies:
    numpy, pandas, matplotlib
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


G_STD = 9.80665  # reference gravity


# ---------- helpers --------------------------------------------------------- #
def reltime_to_sec(ts: str) -> float:
    """Convert 'HH:MM:SS:ms' to seconds (float)."""
    hh, mm, ss, ms = map(int, ts.split(":"))
    return hh * 3600 + mm * 60 + ss + ms / 1000


def estimate_gravity_vector(df: pd.DataFrame) -> np.ndarray:
    """
    Robustly estimate the gravity + bias vector using the lowest‑variance
    samples and re‑scale it to |g| = 9.80665 m/s².
    """
    a_mag = df["A_mag"].to_numpy()
    var = pd.Series(a_mag).rolling(window=3, center=True).var().to_numpy()

    # handle NaNs on edges
    if np.all(np.isnan(var)):
        var[:] = 0.0
    else:
        filler = np.nanmedian(var[np.isfinite(var)])
        var = np.nan_to_num(var, nan=filler)

    mask = var <= np.nanpercentile(var, 30)  # lowest 30 % variance
    A = df.loc[mask, ["Ax", "Ay", "Az"]].to_numpy()
    if A.size == 0:
        A = df[["Ax", "Ay", "Az"]].to_numpy()

    mags = np.linalg.norm(A, axis=1)
    w = 1.0 / (1.0 + (mags - G_STD) ** 2)  # Huber‑like weighting
    w /= w.sum() or 1.0

    g_vec = (A * w[:, None]).sum(axis=0)
    g_vec = g_vec / np.linalg.norm(g_vec) * G_STD
    return g_vec


def derive_kinematics(df: pd.DataFrame, radius: float) -> pd.DataFrame:
    """
    Add gravity‑compensated dynamic axes, alpha, and omega estimates.
    """
    out = df.copy()

    # --- gravity compensation ---
    gx, gy, gz = estimate_gravity_vector(out)
    out["gx"], out["gy"], out["gz"] = gx, gy, gz
    out["ax_dyn"] = out["Ax"] - gx
    out["ay_dyn"] = out["Ay"] - gy
    out["az_dyn"] = out["Az"] - gz

    # axis mapping (approx.)
    out["a_t"] = out["az_dyn"]          # tangential
    out["a_r"] = -out["ay_dyn"]         # radial (centripetal)

    out["alpha_est"] = out["a_t"] / radius

    # integrate alpha to get omega_int on irregular grid
    t = out["t"].to_numpy()
    alpha = out["alpha_est"].to_numpy()
    omega_int = np.zeros_like(alpha)
    for i in range(1, len(alpha)):
        dt = t[i] - t[i - 1]
        omega_int[i] = omega_int[i - 1] + 0.5 * (alpha[i] + alpha[i - 1]) * dt
    out["omega_int"] = omega_int

    # constrained smoothing for final ω
    out["omega_cons"] = estimate_omega_with_constraints(out, radius)

    return out


def estimate_omega_with_constraints(
    df: pd.DataFrame,
    r: float,
    w1: float = 1.0,
    w2: float = 0.05,
    w3: float = 0.01,
    omega_max: float = np.deg2rad(5.0),
) -> np.ndarray:
    """
    Solve for ω(t) subject to:
        •   ω̇ ≈ α         (weight w1)
        •   r ω² ≈ a_r    (weight w2 – small)
        •   smoothness    (weight w3)
        •   |ω| ≤ omega_max
    Works on the irregular sample grid given in df.
    """
    t = df["t"].to_numpy()
    alpha = df["alpha_est"].to_numpy()
    a_r = df["a_r"].to_numpy()
    n = len(t)

    # initial ω from integration
    omega = np.zeros(n)
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        omega[i] = omega[i - 1] + 0.5 * (alpha[i] + alpha[i - 1]) * dt

    # build banded system for a single Gauss‑Newton step and iterate
    for _ in range(8):
        A = np.zeros((n, n))
        b = np.zeros(n)

        # term 1: ω̇ – α
        for i in range(1, n):
            dt = t[i] - t[i - 1]
            if dt <= 0:
                continue
            c = w1 / (dt**2)
            A[i, i] += c
            A[i - 1, i - 1] += c
            A[i, i - 1] += -c
            A[i - 1, i] += -c
            b[i] += w1 * alpha[i] / dt
            b[i - 1] += -w1 * alpha[i] / dt

        # term 2: r ω² – a_r  (linearised)
        for i in range(n):
            J = 2.0 * r * omega[i]
            A[i, i] += w2 * (J**2)
            b[i] += w2 * J * (a_r[i] - r * omega[i] ** 2)

        # term 3: smoothness (Δω)²
        for i in range(1, n):
            A[i, i] += w3
            A[i - 1, i - 1] += w3
            A[i, i - 1] += -w3
            A[i - 1, i] += -w3

        # regularisation for invertibility
        A += 1e-9 * np.eye(n)

        try:
            omega = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            break

        omega = np.clip(omega, -omega_max, omega_max)

    return omega


def plot_diagnostics(df: pd.DataFrame, name: str):
    """Generate four diagnostic figures."""
    t = df["t"]

    fig1, ax = plt.subplots()
    ax.plot(t, df["Ax"], label="Ax")
    ax.plot(t, df["Ay"], label="Ay")
    ax.plot(t, df["Az"], label="Az")
    ax.set(xlabel="t (s)", ylabel="Accel (m/s²)", title=f"{name} raw axes")
    ax.legend()
    fig1.tight_layout()

    fig2, ax = plt.subplots()
    ax.plot(t, df["A_mag"], label="|A|")
    ax.axhline(G_STD, ls="--", label="g")
    ax.set(xlabel="t (s)", ylabel="Magnitude (m/s²)",
           title=f"{name} accel magnitude")
    ax.legend()
    fig2.tight_layout()

    fig3, ax = plt.subplots()
    ax.plot(t, df["a_t"], label="a_t (tangential)")
    ax.plot(t, df["a_r"], label="a_r (radial)")
    ax.set(xlabel="
