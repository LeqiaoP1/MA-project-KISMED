#!/usr/bin/env python3
"""Generate stakeholder-ready PNG figures for the four Stage-2 evaluation takeaway notes.

All values are loaded directly from archived Fold-0 evaluation JSON artifacts under
``code/notes/eval/baselines/tir_resp/artifacts/`` and the recorded tables in
``code/notes/eval/baselines/tir_resp/{mode1_pretext_fold0,adr017_floor_probe_fold0_val,
adr017_pretext_fold0}.md``.

CPU-only utility (safe on login nodes). Run from repository root::

    MPLCONFIGDIR=/tmp/mpl .env/bin/python \
        code/notes/explanation/figures/generate_stage2_takeaway_figures.py
"""
import ast
import glob
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_kismed")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
ARTIFACTS = REPO_ROOT / "code" / "notes" / "eval" / "baselines" / "tir_resp" / "artifacts"
OUT_DIR = Path(__file__).resolve().parent

# Colorblind-friendly editorial palette
C_NAVY = "#1F3B63"
C_TEAL = "#1B8A7A"
C_BLUE = "#2E6FB8"
C_CORAL = "#C84B31"
C_AMBER = "#D9822B"
C_GRAY = "#6B7280"
C_LGRAY = "#E5E7EB"
C_BG = "#FFFFFF"
C_PASS_BG = "#E8F5E9"
C_FAIL_BG = "#FDECEC"
C_WARN_BG = "#FEF6E4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#1E293B",
    "figure.facecolor": C_BG,
    "axes.facecolor": C_BG,
    "savefig.dpi": 220,
    "savefig.facecolor": C_BG,
})


def _load(name: str) -> dict:
    with open(ARTIFACTS / name, "r", encoding="utf-8") as fh:
        return json.load(fh)


def make_takeaway1():
    """Takeaway 1: Matched 2-stream ADR-007 pure MSE vs. ADR-008 composite (TIR-200 & TIR-900)."""
    m1 = _load("mode1_pretext_fold0_summary.json")
    rs = _load("remote_sensing_fold0_summary.json")
    a7_m1 = _load("adr007_mode1_fold0_summary.json")
    a7_rs = _load("adr007_remote_sensing_fold0_summary.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )
    fig.suptitle(
        "Takeaway 1: ADR-008 Beats Matched 2-Stream Pure MSE by +0.08–0.09 Paired r (Fold-0 Test, n = 27)",
        fontsize=12.6, fontweight="bold", y=0.98,
    )

    # --- Panel A: Grouped bar chart (Mode-1 TIR-200 & Full-TIR TIR-900 only) ---
    groups = ["Mode-1 TIR-200\n(200 tok, K_resp = 0)", "Full-TIR TIR-900\n(900 tok, K_resp = 0)"]
    a7_recs = [a7_m1, a7_rs]
    a8_recs = [m1, rs]
    a7_vals = [d["subject_aggregate"]["r_masked_median"]["median"] for d in a7_recs]
    a7_lo = [d["subject_aggregate"]["r_masked_median"]["lo"] for d in a7_recs]
    a7_hi = [d["subject_aggregate"]["r_masked_median"]["hi"] for d in a7_recs]
    a8_vals = [d["subject_aggregate"]["r_masked_median"]["median"] for d in a8_recs]
    a8_lo = [d["subject_aggregate"]["r_masked_median"]["lo"] for d in a8_recs]
    a8_hi = [d["subject_aggregate"]["r_masked_median"]["hi"] for d in a8_recs]

    x = np.arange(len(groups))
    w = 0.30
    ax1.bar(x - w/2, a7_vals, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.75, zorder=3)
    ax1.bar(x + w/2, a8_vals, width=w, color=[C_BLUE, C_TEAL], edgecolor="#1E293B", lw=0.75, zorder=3)

    for i in range(len(groups)):
        ax1.errorbar(
            x[i] - w/2, a7_vals[i],
            yerr=[[a7_vals[i] - a7_lo[i]], [a7_hi[i] - a7_vals[i]]],
            fmt="none", ecolor="#334155", elinewidth=1.35, capsize=4.5, zorder=4,
        )
        ax1.errorbar(
            x[i] + w/2, a8_vals[i],
            yerr=[[a8_vals[i] - a8_lo[i]], [a8_hi[i] - a8_vals[i]]],
            fmt="none", ecolor="#0F172A", elinewidth=1.45, capsize=4.5, zorder=4,
        )
        ax1.text(x[i] - w/2, a7_hi[i] + 0.015, f"{a7_vals[i]:+.3f}",
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#475569")
        ax1.text(x[i] + w/2, a8_hi[i] + 0.015, f"{a8_vals[i]:+.3f}",
                 ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#0F172A")

    # Paired delta callouts above Mode-1 and TIR-900
    ax1.text(0.0, 0.47, "Paired Δ = +0.082\n[+0.052, +0.109]\n(t = +14.2, 64.9% wins)",
             ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.85))
    ax1.text(1.0, 0.59, "Paired Δ = +0.090\n[+0.049, +0.130]\n(t = +12.7, 64.7% wins)",
             ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.85))

    ax1.axhspan(0.0, 0.10, color=C_FAIL_BG, alpha=0.8, zorder=1)
    ax1.axhline(0.10, color=C_CORAL, linestyle="--", linewidth=1.1, zorder=2)
    ax1.axhline(0.35, color=C_TEAL, linestyle=":", linewidth=1.25, zorder=2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.2)
    ax1.set_ylabel("Subject-median masked Pearson r (K_resp = 0)")
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(-0.02, 0.74)
    ax1.grid(axis="y", color=C_LGRAY, linestyle="-", linewidth=0.7, zorder=0)
    ax1.set_title("A. Head-to-head: ADR-007 pure MSE vs. ADR-008 (95% CIs)", pad=10)
    leg_a = [
        mpatches.Patch(color="#94A3B8", label="ADR-007 Pure MSE (2-stream)"),
        mpatches.Patch(color=C_BLUE, label="ADR-008 TIR-200 / TIR-900 (teal)"),
        plt.Line2D([0], [0], color=C_CORAL, ls="--", lw=1.1, label="Collapse/noise floor (+0.10)"),
        plt.Line2D([0], [0], color=C_TEAL, ls=":", lw=1.25, label="Mode-1 target (+0.35)"),
    ]
    ax1.legend(handles=leg_a, loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel B: Per-subject Var(ŷ) vs r (ADR-007 vs ADR-008, TIR-200 & TIR-900) ---
    for data, name, col, mk, alp in [
        (a7_m1, "ADR-007 Pure MSE TIR-200", "#64748B", "v", 0.60),
        (a7_rs, "ADR-007 Pure MSE TIR-900", C_AMBER, "P", 0.68),
        (m1, "ADR-008 TIR-200", C_BLUE, "o", 0.75),
        (rs, "ADR-008 TIR-900", C_TEAL, "s", 0.75),
    ]:
        rows = data["subject_aggregate"]["per_subject"]
        vx = [r["median_var_hat"] for r in rows]
        ry = [r["median_r_masked"] for r in rows]
        ax2.scatter(vx, ry, s=38, alpha=alp, color=col, marker=mk,
                    edgecolors="white", linewidth=0.45, label=name, zorder=3)
        ax2.scatter(
            [data["subject_aggregate"]["var_hat_median"]["median"]],
            [data["subject_aggregate"]["r_masked_median"]["median"]],
            s=140, color=col, marker="D", edgecolors="#0F172A", linewidth=1.2, zorder=5,
        )

    ax2.axvspan(0.0, 0.10, color=C_FAIL_BG, alpha=0.75, zorder=1)
    ax2.axvline(0.10, color=C_CORAL, linestyle="--", linewidth=1.0, zorder=2)
    ax2.axvline(0.60, color=C_TEAL, linestyle=":", linewidth=1.1, zorder=2)
    ax2.axhline(0.10, color=C_CORAL, linestyle="--", linewidth=1.0, zorder=2)
    ax2.axhline(0.0, color="#94A3B8", linewidth=0.7, zorder=2)

    ax2.text(0.05, 0.78, "Mean\ncollapse\n(<0.10)", ha="center", va="top",
             fontsize=7.8, color=C_CORAL, fontweight="bold")
    ax2.text(0.615, 0.78, "Var target\n(≥0.60)", ha="left", va="top",
             fontsize=7.8, color=C_TEAL, fontweight="bold")
    ax2.annotate(
        "Pure MSE avoids Var collapse\n(0.40–0.62) but trails in r & MSE\n(MSE 1.04–1.22 > 1.00 const)",
        xy=(0.616, 0.227), xytext=(0.14, -0.24),
        fontsize=8.0, color="#334155", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#64748B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0, connectionstyle="arc3,rad=0.18"),
        zorder=6,
    )

    ax2.set_xlabel("Subject-median predicted variance Var(ŷ) [z² units; target Var(y) = 1.0]")
    ax2.set_ylabel("Subject-median masked Pearson r")
    ax2.set_xlim(0.0, 0.92)
    ax2.set_ylim(-0.32, 0.82)
    ax2.grid(True, color=C_LGRAY, linestyle="-", linewidth=0.7, zorder=0)
    ax2.set_title("B. Per-subject Var(ŷ) vs. r (diamonds = medians)", pad=10)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.12, 0.99), fontsize=7.8,
               frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.text(
        0.5, 0.005,
        "Source: code/notes/eval/baselines/tir_resp/artifacts/{mode1_pretext,remote_sensing,adr007_mode1,adr007_remote_sensing,adr008_vs_adr007_paired}_fold0*.json.",
        ha="center", fontsize=7.6, color=C_GRAY,
    )
    out = OUT_DIR / "stage2_takeaway1_collapse_and_content_control.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def make_takeaway2():
    """Takeaway 2: Spectral peak rate error (>3 bpm) and wide subject/task spread."""
    m1 = _load("mode1_pretext_fold0_summary.json")
    rs = _load("remote_sensing_fold0_summary.json")

    m1_rows = {r["subject"]: r for r in m1["subject_aggregate"]["per_subject"]}
    rs_rows = {r["subject"]: r for r in rs["subject_aggregate"]["per_subject"]}

    # Sort subjects by Mode-1 median_r_masked ascending
    subjs = sorted(m1_rows.keys(), key=lambda s: m1_rows[s]["median_r_masked"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 6.2), gridspec_kw={"width_ratios": [1.15, 1.05]}
    )
    fig.suptitle(
        "Takeaway 2: Inter-Subject Spread and Spectral Rate Error Are the Main Remaining Gaps (ADR-008 Fold-0)",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # --- Panel A: Per-subject horizontal spread ---
    y = np.arange(len(subjs))
    r_m1 = [m1_rows[s]["median_r_masked"] for s in subjs]
    r_rs = [rs_rows[s]["median_r_masked"] for s in subjs]
    bar_cols = [C_CORAL if v < 0.10 else (C_TEAL if v >= 0.35 else C_BLUE) for v in r_m1]

    ax1.barh(y, r_m1, height=0.68, color=bar_cols, alpha=0.85, edgecolor="none", zorder=3)
    ax1.scatter(r_rs, y, s=34, color="#0F172A", marker="D", zorder=4)

    ax1.axvspan(-0.30, 0.10, color=C_FAIL_BG, alpha=0.65, zorder=1)
    ax1.axvline(0.0, color="#64748B", linewidth=0.8, zorder=2)
    ax1.axvline(0.10, color=C_CORAL, linestyle="--", linewidth=1.0, zorder=2)
    ax1.axvline(0.35, color=C_TEAL, linestyle=":", linewidth=1.2, zorder=2)

    ax1.set_yticks(y)
    ax1.set_yticklabels(
        [f"{s} (n={m1_rows[s]['n_clips']})" for s in subjs],
        fontsize=7.6,
    )
    ax1.set_xlabel("Per-subject median masked Pearson r")
    ax1.set_xlim(-0.30, 0.80)
    ax1.grid(axis="x", color=C_LGRAY, linestyle="-", linewidth=0.7, zorder=0)
    ax1.set_title("A. 27 held-out subjects span r = −0.18 to +0.65 (Mode 1)", pad=10)

    leg_handles = [
        mpatches.Patch(color=C_TEAL, label="Mode-1 TIR-200 (r ≥ +0.35)"),
        mpatches.Patch(color=C_BLUE, label="Mode-1 TIR-200 (+0.10 to +0.35)"),
        mpatches.Patch(color=C_CORAL, label="Mode-1 TIR-200 (< +0.10)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#0F172A",
                   markersize=6.2, label="Full-TIR TIR-900 (budget-exempt)"),
    ]
    ax1.legend(handles=leg_handles, loc="lower right", fontsize=7.6,
               frameon=True, facecolor="white", framealpha=0.96)
    ax1.annotate(
        "3 subjects near\ncollapse (r < 0.10)",
        xy=(0.015, 2.0), xytext=(0.30, 6.2),
        fontsize=8.1, color=C_CORAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor=C_CORAL, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0, connectionstyle="arc3,rad=0.15"),
        zorder=5,
    )

    # --- Panel B: Top = Peak Error vs r; Bottom = Task Distortion Tiers ---
    # Use gridspec inside ax2 position by replacing ax2 with 2 stacked axes
    pos = ax2.get_position()
    ax2.remove()
    gs_right = fig.add_gridspec(2, 1, left=0.54, right=0.98, top=0.87, bottom=0.10,
                                height_ratios=[1.55, 1.0], hspace=0.40)
    ax2_top = fig.add_subplot(gs_right[0, 0])
    ax2_bot = fig.add_subplot(gs_right[1, 0])

    # Top-right: per-subject spectral peak error vs r
    pe_m1 = [m1_rows[s]["median_peak_err_bpm"] for s in subjs]
    pe_rs = [rs_rows[s]["median_peak_err_bpm"] for s in subjs]

    ax2_top.axhspan(3.0, 12.5, color=C_FAIL_BG, alpha=0.65, zorder=1)
    ax2_top.axhspan(0.0, 1.5, color=C_PASS_BG, alpha=0.75, zorder=1)
    ax2_top.axhline(3.0, color=C_CORAL, linestyle="--", linewidth=1.0, zorder=2)
    ax2_top.axhline(1.5, color=C_TEAL, linestyle=":", linewidth=1.1, zorder=2)

    ax2_top.scatter(r_m1, pe_m1, s=40, color=C_BLUE, alpha=0.8, edgecolors="white",
                    lw=0.5, label="TIR-200 (med 4.92 bpm)", zorder=3)
    ax2_top.scatter(r_rs, pe_rs, s=36, color=C_TEAL, marker="s", alpha=0.75, edgecolors="white",
                    lw=0.5, label="TIR-900 (med 3.66 bpm)", zorder=3)

    n_fail_m1 = sum(v > 3.0 for v in pe_m1)
    n_fail_rs = sum(v > 3.0 for v in pe_rs)
    ax2_top.text(-0.22, 11.4, f"Failure band (> 3.0 bpm): {n_fail_m1}/27 (TIR-200), {n_fail_rs}/27 (TIR-900)",
                 fontsize=8.2, color=C_CORAL, fontweight="bold")
    ax2_top.text(0.76, 0.55, "Target ≤ 1.5 bpm", ha="right", fontsize=8.0,
                 color=C_TEAL, fontweight="bold")

    ax2_top.set_xlabel("Per-subject median masked Pearson r")
    ax2_top.set_ylabel("Spectral peak error (bpm)")
    ax2_top.set_xlim(-0.25, 0.78)
    ax2_top.set_ylim(0.0, 12.2)
    ax2_top.grid(True, color=C_LGRAY, linestyle="-", linewidth=0.7, zorder=0)
    ax2_top.set_title("B. Dominant breathing-rate error stays above 3.0 bpm", pad=8)
    ax2_top.legend(loc="upper right", bbox_to_anchor=(0.99, 0.88), fontsize=8.0,
                   frameon=True, facecolor="white", framealpha=0.92)

    # Bottom-right: Task-level Mode-1 medians (from mode1_pretext_fold0.md)
    tasks = ["T3", "T2", "T5", "T9", "T8", "T10", "T7", "T6", "T1", "T4"]
    t_vals = [0.56, 0.39, 0.34, 0.36, 0.32, 0.30, 0.29, 0.26, 0.25, 0.18]
    t_cols = [C_TEAL]*3 + [C_AMBER]*5 + [C_CORAL]*2
    tx = np.arange(len(tasks))
    ax2_bot.bar(tx, t_vals, width=0.62, color=t_cols, edgecolor="#1E293B", lw=0.6, zorder=3)
    for i, v in enumerate(t_vals):
        ax2_bot.text(tx[i], v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax2_bot.set_xticks(tx)
    ax2_bot.set_xticklabels(tasks, fontsize=8.5)
    ax2_bot.set_ylabel("Clip-median r")
    ax2_bot.set_ylim(0.0, 0.68)
    ax2_bot.grid(axis="y", color=C_LGRAY, linestyle="-", linewidth=0.7, zorder=0)
    ax2_bot.set_title("C. Task tier spread (passive ~0.43 > high-dist. ~0.31 > startle ~0.21)", pad=8)

    p_patches = [
        mpatches.Patch(color=C_TEAL, label="Passive (T2,T3,T5)"),
        mpatches.Patch(color=C_AMBER, label="High distortion (T6–T10)"),
        mpatches.Patch(color=C_CORAL, label="Expression/startle (T1,T4)"),
    ]
    ax2_bot.legend(handles=p_patches, loc="upper right", fontsize=7.6,
                   frameon=True, facecolor="white", framealpha=0.92)

    # Adjust left panel to align nicely with right gridspec
    ax1.set_position([0.11, 0.10, 0.36, 0.77])

    fig.text(
        0.5, 0.012,
        "Source: mode1_pretext_fold0_summary.json, remote_sensing_fold0_summary.json, and task decomposition in mode1_pretext_fold0.md (n = 1,742 clips, 27 subjects).",
        ha="center", fontsize=7.8, color=C_GRAY,
    )
    out = OUT_DIR / "stage2_takeaway2_subject_spread_and_rate_error.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def make_takeaway3():
    """Takeaway 3: ADR-017 closes Mode-2 shortcut (G0/G2 PASS) but ties on remote sensing."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    fig.suptitle(
        "Takeaway 3: Masked-Span Placement (ADR-017) Closes the Inpainting Shortcut, But Ties on Remote Sensing",
        fontsize=12.8, fontweight="bold", y=0.98,
    )

    # --- Panel A: Mode-2 Inpainting — Scattered vs Masked Span (Model vs np.interp) ---
    # TIR 100 / RESP 100 from adr017_floor_probe_fold0_val.md, adr017_pretext_fold0.md, multimae_style_panel.md
    # TIR 150 / RESP 50 loaded directly from Slurm 57677506 archived summaries
    a8_150 = _load("adr008_tir150_resp50_fold0_summary.json")
    a17_150 = _load("adr017_tir150_resp50_fold0_summary.json")

    cats = [
        "Scattered\nTIR 100 / RESP 100\n(ADR-008)",
        "Scattered\nTIR 150 / RESP 50\n(ADR-008)",
        "Masked-Span\nTIR 100 / RESP 100\n(ADR-017)",
        "Masked-Span\nTIR 150 / RESP 50\n(ADR-017)",
    ]
    interp_r = [
        0.9991,
        a8_150["summary"]["r_masked_interp"]["mean"],
        0.4408,
        a17_150["summary"]["r_masked_interp"]["mean"],
    ]
    model_r = [
        0.9989,
        a8_150["subject_aggregate"]["r_masked_median"]["median"],
        0.8595,
        a17_150["subject_aggregate"]["r_masked_median"]["median"],
    ]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w/2, interp_r, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.7,
                 label="No-video floor (np.interp)", zorder=3)
    b2 = ax1.bar(x + w/2, model_r, width=w, color=C_TEAL, edgecolor="#1E293B", lw=0.7,
                 label="Stage-2 model (subject median)", zorder=3)

    for i in range(len(cats)):
        ax1.text(x[i] - w/2, interp_r[i] + 0.018, f"{interp_r[i]:.3f}",
                 ha="center", va="bottom", fontsize=8.1, color="#475569")
        ax1.text(x[i] + w/2, model_r[i] + 0.018, f"{model_r[i]:.3f}",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_NAVY)

    ax1.axvline(1.5, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
    ax1.text(0.5, 0.22, "Shortcut regime:\nnp.interp alone gets r > 0.99\n(MSE 0.002–0.020)\n→ no video needed",
             ha="center", va="center", fontsize=8.1, color="#475569",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax1.annotate(
        "G2 PASS: paired Δ\n+0.357 / +0.388\n(95% CI > 0)\nnp.interp MSE > const",
        xy=(2.5, 0.62), xytext=(2.5, 0.14), ha="center",
        fontsize=8.1, color=C_TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=C_PASS_BG, edgecolor=C_TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylabel("Masked Pearson r")
    ax1.set_ylim(0.0, 1.14)
    ax1.grid(axis="y", color=C_LGRAY, linestyle="-", linewidth=0.7, zorder=0)
    ax1.set_title("A. Mode-2 inpainting: shortcut closed by 2–4 s masked spans", pad=10)
    ax1.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white")

    # --- Panel B: Paired Clip-Aligned Delta (ADR-017 − ADR-008) on Zero-Resp Sensing ---
    # Exact paired values from adr017_pretext_fold0.md (1742/1742 matched clips, 27 subjects)
    rows = [
        ("TIR-900  r_masked\n(49.3% clip wins)", +0.0078, -0.0219, +0.0511, C_GRAY, "Tie (CI spans 0)"),
        ("Mode-1 TIR-200  r_masked\n(43.7% clip wins)", -0.0283, -0.0501, -0.0113, C_CORAL, "Slightly worse"),
        ("TIR-900-rolled  r_masked\n(47.7% clip wins)", -0.0062, -0.0485, +0.0368, C_GRAY, "Tie (control)"),
        ("TIR-900  Var(ŷ)\n(32.5% clip wins)", -0.1053, -0.1318, -0.0961, C_AMBER, "Amplitude shrinkage"),
        ("TIR-900-rolled  Var(ŷ)\n(35.2% clip wins)", -0.0988, -0.1293, -0.0559, C_AMBER, "Same shrinkage\nin rolled control"),
    ]
    y2 = np.arange(len(rows))[::-1]

    ax2.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, zorder=2)
    ax2.axvspan(-0.16, 0.0, color="#FFF7F5", alpha=0.45, zorder=0)
    ax2.axvspan(0.0, 0.12, color="#F0FDF9", alpha=0.45, zorder=0)

    for idx, (lbl, est, lo, hi, col, tag) in enumerate(rows):
        yy = y2[idx]
        ax2.errorbar(
            est, yy, xerr=[[est - lo], [hi - est]],
            fmt="o", color=col, ecolor=col, markersize=7.5, elinewidth=2.0, capsize=4, zorder=4,
        )
        if idx == 1:
            # Place left of error bar so it stays clear of the x=0 line
            ax2.text(
                lo - 0.006, yy + 0.12, f"{est:+.4f}",
                ha="right", va="center", fontsize=8.4, fontweight="bold", color=col,
            )
            ax2.text(
                lo - 0.006, yy - 0.18, tag,
                ha="right", va="center", fontsize=7.8, color="#475569",
            )
        else:
            ax2.text(
                hi + 0.006, yy + 0.12, f"{est:+.4f}",
                ha="left", va="center", fontsize=8.4, fontweight="bold", color=col,
            )
            ax2.text(
                hi + 0.006, yy - 0.18, tag,
                ha="left", va="center", fontsize=7.8, color="#475569",
            )

    ax2.axhline(1.5, color="#CBD5E1", linestyle=":", linewidth=1.0, zorder=1)
    ax2.text(-0.155, 4.35, "← ADR-008 better / higher", fontsize=8.0, color="#64748B", ha="left")
    ax2.text(0.125, 4.35, "ADR-017 better / higher →", fontsize=8.0, color="#64748B", ha="right")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax2.set_xlabel("Paired subject-median Δ (ADR-017 − ADR-008) with 95% bootstrap CI")
    ax2.set_xlim(-0.16, 0.13)
    ax2.set_ylim(-0.6, 4.65)
    ax2.grid(axis="x", color=C_LGRAY, linestyle="-", linewidth=0.7, zorder=0)
    ax2.set_title("B. Zero-respiration (K_resp = 0): paired contrast", pad=10)

    fig.tight_layout(rect=[0, 0.025, 1, 0.93])
    fig.text(
        0.5, 0.006,
        "Source: adr017_floor_probe_fold0_val.md, adr017_pretext_fold0.md, & Slurm 57677506 TIR 150 / RESP 50 probes (test n=1,742 clips, 27 subjects, 5 draws, seed 0).",
        ha="center", fontsize=7.8, color=C_GRAY,
    )
    out = OUT_DIR / "stage2_takeaway3_adr017_inpainting_vs_sensing.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def _box(ax, x, y, w, h, title, body, fc, ec, title_color="#0F172A"):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x + w/2, y + h*0.72, title, ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=title_color, zorder=4)
    ax.text(x + w/2, y + h*0.30, body, ha="center", va="center",
            fontsize=8.0, color="#334155", linespacing=1.28, zorder=4)


def make_takeaway4():
    """Takeaway 4: Stage-2 Clip Diagnostic vs Stage-3 Normative ADR-009 Gate + Readiness."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.35, 0.95]}
    )
    fig.suptitle(
        "Takeaway 4: Current Stage-2 Numbers Are Fold-0 Diagnostics — Not a Scientific Go/No-Go Claim",
        fontsize=12.8, fontweight="bold", y=0.98,
    )

    # --- Panel A: Side-by-side pipeline diagram ---
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("A. Evaluation Protocol Gap: What Exists Today vs. What Gates Adoption", pad=6)

    # Column headers
    ax1.text(0.24, 0.95, "CURRENT: Stage-2 Clip Probe", ha="center", va="center",
             fontsize=10.2, fontweight="bold", color=C_BLUE)
    ax1.text(0.24, 0.90, "(runners/run_eval_recon.py — Non-gating)", ha="center", va="center",
             fontsize=8.2, color=C_GRAY)

    ax1.text(0.76, 0.95, "REQUIRED: Stage-3 ADR-009 Gate", ha="center", va="center",
             fontsize=10.2, fontweight="bold", color=C_TEAL)
    ax1.text(0.76, 0.90, "(run_waveform.py → run_evaluate_kfold.py)", ha="center", va="center",
             fontsize=8.2, color=C_GRAY)

    # Divider
    ax1.plot([0.50, 0.50], [0.04, 0.96], color="#CBD5E1", linestyle="--", lw=1.0)

    # Left column boxes (Stage-2)
    left_steps = [
        ("1. Data Scope", "Fold 0 test only (27 subjects, 1,742 clips)\nFrozen Stage-2 encoder + decoder", "#EFF6FF", C_BLUE),
        ("2. Unit of Scoring", "Independent 8 s clips (no session stitching)\nNo resp_cache hole-mask alignment", "#EFF6FF", C_BLUE),
        ("3. Metrics", "Unfiltered r_masked, Var(ŷ), peak_err_bpm\nNo 0.10–0.60 Hz bandpass or single-tone floor", "#EFF6FF", C_BLUE),
        ("4. Decision Power", "Diagnostic health check ONLY\n(collapse check, content control, inpainting)", C_WARN_BG, C_AMBER),
    ]
    ys = [0.70, 0.49, 0.28, 0.07]
    for i, (t, b, fc, ec) in enumerate(left_steps):
        _box(ax1, 0.03, ys[i], 0.42, 0.145, t, b, fc, ec, title_color=C_NAVY if i < 3 else "#92400E")
        if i < 3:
            ax1.annotate("", xy=(0.24, ys[i+1] + 0.162), xytext=(0.24, ys[i] - 0.015),
                         arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4))

    # Right column boxes (Stage-3 ADR-009)
    right_steps = [
        ("1. Data Scope", "All 5 subject-disjoint folds (~139 subjects)\nIdentical Stage-3 fine-tune vs. ADR-007 pure-MSE", "#ECFDF5", C_TEAL),
        ("2. Session Assembly", "Hann overlap-add into continuous sessions\nANDed with ADR-003 resp_cache validity mask", "#ECFDF5", C_TEAL),
        ("3. Normative Metrics", "Headline: band-limited Pearson (0.10–0.60 Hz)\n+ BPM MAE, PSD MAE, beat single-tone (>50% subj)", "#ECFDF5", C_TEAL),
        ("4. Decision Power", "Scientific Go/No-Go Gate (ADR-008 §3.3)\nAdopt iff pooled Δ ≥ +0.02 (95% CI > 0)", C_PASS_BG, C_TEAL),
    ]
    for i, (t, b, fc, ec) in enumerate(right_steps):
        _box(ax1, 0.55, ys[i], 0.42, 0.145, t, b, fc, ec, title_color="#065F46")
        if i < 3:
            ax1.annotate("", xy=(0.76, ys[i+1] + 0.162), xytext=(0.76, ys[i] - 0.015),
                         arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4))

    # --- Panel B: Readiness Matrix ---
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("B. Evidence Checklist Toward Adoption Decision", pad=6)

    items = [
        ("ADR-008 Fold-0 Stage-2 pretext probes", "DONE", C_TEAL, C_PASS_BG,
         "Mode-1 +0.326, TIR-900 +0.382, rolled +0.082"),
        ("ADR-017 Fold-0 floor (G0) & pretext (G2/G3)", "DONE", C_TEAL, C_PASS_BG,
         "Inpainting PASS; remote sensing tied (+0.008)"),
        ("Matched Fold-0 ADR-007 pure-MSE baseline", "DONE", C_TEAL, C_PASS_BG,
         "Mode-1 +0.227, TIR-900 +0.289; ADR-008 Δ +0.08–0.09"),
        ("5-fold Stage-2 pre-training (both arms)", "PENDING", C_AMBER, C_WARN_BG,
         "Only Fold 0 exists; 4 folds remaining"),
        ("5-fold Stage-3 fine-tune + ADR-009 session eval", "PENDING", C_CORAL, C_FAIL_BG,
         "Required gating milestone (Δ ≥ +0.02, 95% CI > 0)"),
    ]

    row_ys = np.linspace(0.80, 0.10, len(items))
    for yy, (name, status, col, bg, detail) in zip(row_ys, items):
        card = FancyBboxPatch(
            (0.02, yy - 0.065), 0.96, 0.135,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.9, zorder=2,
        )
        ax2.add_patch(card)
        badge = FancyBboxPatch(
            (0.75, yy - 0.022), 0.20, 0.058,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=bg, edgecolor=col, linewidth=1.0, zorder=3,
        )
        ax2.add_patch(badge)
        ax2.text(0.85, yy + 0.007, status, ha="center", va="center",
                 fontsize=8.0, fontweight="bold", color=col, zorder=4)
        ax2.text(0.05, yy + 0.022, name, ha="left", va="center",
                 fontsize=8.7, fontweight="bold", color="#0F172A", zorder=4)
        ax2.text(0.05, yy - 0.030, detail, ha="left", va="center",
                 fontsize=7.8, color="#475569", zorder=4)

    fig.tight_layout(rect=[0, 0.025, 1, 0.93])
    fig.text(
        0.5, 0.006,
        "Source: code/notes/design/ADR-008-composite-objective-and-cross-modal-alignment.md (§3.2–§3.3), ADR-009-resp-waveform-evaluation-protocol.md, and code/runners/run_eval_recon.py.",
        ha="center", fontsize=7.8, color=C_GRAY,
    )
    out = OUT_DIR / "stage2_takeaway4_eval_pipeline_and_gates.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def _parse_pretrain_logs(needle: str) -> dict:
    """Parse per-epoch stats dicts from Slurm pretrain logs matching ``needle``."""
    rows = {}
    log_glob = str(REPO_ROOT / "code" / "logs" / "adr001_pretrain_*.out")
    for p in sorted(glob.glob(log_glob)):
        txt = Path(p).read_text(encoding="utf-8", errors="ignore")
        if needle not in txt:
            continue
        for m in re.finditer(r"Epoch (\d+) stats: (\{.*\})", txt):
            rows[int(m.group(1))] = ast.literal_eval(m.group(2))
    return rows


def _rolling_median(y: np.ndarray, win: int = 7) -> np.ndarray:
    half = win // 2
    out = np.empty_like(y, dtype=np.float64)
    for i in range(len(y)):
        lo = max(0, i - half)
        hi = min(len(y), i + half + 1)
        out[i] = np.median(y[lo:hi])
    return out


def make_idea_b_grad_balance():
    """ADR-008 Idea B: Single-run --grad_balance_freq 50 diagnostic (Fold-0, 150 epochs)."""
    a8 = _parse_pretrain_logs("adr008_2stream_fold0")
    if not a8:
        print("skipping idea_b_grad_balance: ADR-008 pretrain logs not found")
        return

    e8 = np.array(sorted(a8.keys()))
    gr8 = np.array([a8[e]["grad_ratio_resp_to_tir"] for e in e8], dtype=np.float64)
    gn_t8 = np.array([a8[e]["grad_norm_tir"] for e in e8], dtype=np.float64)
    gn_r8 = np.array([a8[e]["grad_norm_resp"] for e in e8], dtype=np.float64)
    mt8 = np.array([a8[e]["mse_tir"] for e in e8], dtype=np.float64)
    mr8 = np.array([a8[e]["mse_resp"] for e in e8], dtype=np.float64)

    p1_med8 = float(np.median(gr8[e8 < 20]))
    p2_vals = gr8[e8 >= 20]
    p2_med8 = float(np.median(p2_vals))
    p2_q25 = float(np.percentile(p2_vals, 25))
    p2_q75 = float(np.percentile(p2_vals, 75))

    fig = plt.figure(figsize=(13.6, 5.9))
    fig.suptitle(
        "ADR-008 Gradient-Balance Diagnostic (--grad_balance_freq 50, Fold-0, λ_resp = 5.0, 150 Epochs)",
        fontsize=12.6, fontweight="bold", y=0.975,
    )
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.05, 1.0],
                          left=0.07, right=0.98, top=0.87, bottom=0.11, wspace=0.25, hspace=0.38)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2_top = fig.add_subplot(gs[0, 1])
    ax2_bot = fig.add_subplot(gs[1, 1])

    # --- Panel A: ADR-008 grad_ratio_resp_to_tir across all 150 epochs (log scale) ---
    ax1.axhspan(0.05, 0.50, color=C_PASS_BG, alpha=0.85, zorder=1,
                label="ADR-008 §3.2 nominal band [0.05, 0.50]")
    ax1.axhspan(p2_q25, p2_q75, xmin=20/149.0, xmax=1.0, color="#CCFBF1", alpha=0.55, zorder=1,
                label=f"Phase-II IQR [{p2_q25:.1f}, {p2_q75:.1f}] (med {p2_med8:.1f})")
    ax1.axhline(1e-3, color=C_CORAL, ls="--", lw=1.1, zorder=2,
                label="Dilution failure floor (< 1e−3)")
    ax1.axhline(1.0, color="#94A3B8", ls=":", lw=1.0, zorder=2)
    ax1.axvline(20, color="#475569", ls="-.", lw=1.05, zorder=2)

    ax1.plot(e8, gr8, color=C_TEAL, alpha=0.30, lw=1.0, zorder=3,
             label="Per-epoch mean ratio (raw)")
    ax1.plot(e8, _rolling_median(gr8, 7), color=C_TEAL, lw=2.3, zorder=4,
             label="7-epoch rolling median")

    ax1.text(22, 620, "Phase II begins (epoch 20:\np_virtual 0.10 → 0.50)",
             fontsize=8.0, color="#334155", va="top")
    ax1.text(10, 42, f"Phase I\nmed {p1_med8:.0f}", ha="center", va="top",
             fontsize=7.9, color=C_NAVY, fontweight="bold")
    ax1.text(147, 0.0014, "Dilution floor (1e−3)", ha="right", va="bottom",
             fontsize=7.8, color=C_CORAL, fontweight="bold")
    ax1.text(147, 1.18, "1:1 parity", ha="right", va="bottom",
             fontsize=7.6, color="#64748B")

    ax1.annotate(
        f"Phase-II median = {p2_med8:.1f}\n(clears dilution floor; sits above [0.05, 0.50]\n— isolating λ_resp requires fixed-loss sweep)",
        xy=(88, 66.5), xytext=(36, 4.2),
        fontsize=7.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor=C_TEAL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax1.set_yscale("log")
    ax1.set_xlim(0, 149)
    ax1.set_ylim(5e-4, 1000)
    ax1.set_xlabel("Training epoch (logged every 50 steps via --grad_balance_freq 50)")
    ax1.set_ylabel("Gradient ratio  ‖∇_{z_tir}(λ_resp L_resp)‖₂ / ‖∇_{z_tir} L_tir‖₂")
    ax1.grid(True, which="major", color=C_LGRAY, lw=0.7, zorder=0)
    ax1.set_title("A. ADR-008 shared-encoder gradient ratio across 150 epochs", pad=9)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel B (top): ADR-008 component gradient norms at z_tir ---
    ax2_top.axvline(20, color="#475569", ls="-.", lw=0.95, zorder=2)
    ax2_top.plot(e8, gn_r8, color=C_TEAL, alpha=0.25, lw=0.9, zorder=3)
    ax2_top.plot(e8, _rolling_median(gn_r8, 7), color=C_TEAL, lw=2.1, zorder=4,
                 label=f"‖∇_{{z_tir}}(λ_resp L_resp)‖₂ (P2 med {np.median(gn_r8[e8 >= 20]):.3f})")
    ax2_top.plot(e8, gn_t8, color=C_NAVY, alpha=0.25, lw=0.9, zorder=3)
    ax2_top.plot(e8, _rolling_median(gn_t8, 7), color=C_NAVY, ls="--", lw=1.9, zorder=4,
                 label=f"‖∇_{{z_tir}} L_tir‖₂ (P2 med {np.median(gn_t8[e8 >= 20]):.4f})")

    ax2_top.set_yscale("log")
    ax2_top.set_xlim(0, 149)
    ax2_top.set_ylim(3e-5, 1.5)
    ax2_top.set_ylabel("L2 grad norm at z_tir")
    ax2_top.grid(True, which="major", color=C_LGRAY, lw=0.7, zorder=0)
    ax2_top.set_title("B. Component gradient norms at z_tir (7-ep med)", pad=8)
    ax2_top.legend(loc="lower right", fontsize=7.7, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel C (bottom): Within-run convergence of mse_tir and mse_resp ---
    ax2_bot.axvline(20, color="#475569", ls="-.", lw=0.95, zorder=2)
    ax2_bot.plot(e8, mt8, color=C_NAVY, lw=2.0,
                 label=f"Raw mse_tir  ({mt8[0]:.2f} → {mt8[-1]:.3f}, no divergence)")
    ax2_bot.plot(e8, mr8, color=C_TEAL, lw=2.0,
                 label=f"Raw mse_resp ({mr8[0]:.2f} → {mr8[-1]:.3f})")

    ax2_bot.set_xlim(0, 149)
    ax2_bot.set_ylim(0.0, 2.0)
    ax2_bot.set_xlabel("Training epoch")
    ax2_bot.set_ylabel("Raw masked MSE")
    ax2_bot.grid(True, color=C_LGRAY, lw=0.7, zorder=0)
    ax2_bot.set_title("C. Within-run convergence of visual & respiration MSE", pad=8)
    ax2_bot.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    fig.text(
        0.5, 0.014,
        "Source: executed 150-epoch Fold-0 ADR-008 Slurm logs (adr008_2stream_fold0; λ_resp=5.0, α/β/γ=1/2/1, λ_align=0.5, --grad_balance_freq 50).",
        ha="center", fontsize=7.6, color=C_GRAY,
    )
    out = OUT_DIR / "adr008_idea_b_grad_balance_fold0.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def make_natural_loss_scales():
    """Show natural unweighted (λ=1) vs weighted (λ=5) gradient scales inside ADR-008."""
    a8 = _parse_pretrain_logs("adr008_2stream_fold0")
    if not a8:
        print("skipping natural_loss_scales: ADR-008 pretrain logs not found")
        return

    lam = 5.0
    e8 = np.array(sorted(a8.keys()))
    gn_tir = np.array([a8[e]["grad_norm_tir"] for e in e8], dtype=np.float64)
    gn_resp_w = np.array([a8[e]["grad_norm_resp"] for e in e8], dtype=np.float64)
    # Exact by linearity of autograd.grad(lam * L_resp, z_tir) = lam * grad(L_resp, z_tir)
    gn_resp_nat = gn_resp_w / lam

    p1 = e8 < 20
    p2 = e8 >= 20

    t_p1, t_p2 = float(np.median(gn_tir[p1])), float(np.median(gn_tir[p2]))
    r_nat_p1, r_nat_p2 = float(np.median(gn_resp_nat[p1])), float(np.median(gn_resp_nat[p2]))
    r_w_p1, r_w_p2 = float(np.median(gn_resp_w[p1])), float(np.median(gn_resp_w[p2]))
    nat_ratio_p1 = float(np.median((gn_resp_nat / gn_tir)[p1]))
    nat_ratio_p2 = float(np.median((gn_resp_nat / gn_tir)[p2]))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.suptitle(
        "Why Explicit Weighting & Observability Matter: Natural Gradient Scales of L_tir vs. L_resp (ADR-008 Fold-0)",
        fontsize=12.4, fontweight="bold", y=0.975,
    )

    # --- Panel A: 150-epoch curves of ||∇ L_tir||, ||∇ L_resp|| (λ=1), ||∇ (5·L_resp)|| ---
    ax1.axvline(20, color="#475569", ls="-.", lw=1.0, zorder=2)

    ax1.plot(e8, gn_resp_w, color=C_TEAL, alpha=0.20, lw=0.9, zorder=3)
    ax1.plot(e8, _rolling_median(gn_resp_w, 7), color=C_TEAL, lw=2.2, zorder=5,
             label=f"Applied ‖∇(5.0 · L_resp)‖₂  (P2 med {r_w_p2:.3f})")

    ax1.plot(e8, gn_resp_nat, color=C_AMBER, alpha=0.22, lw=0.9, zorder=3)
    ax1.plot(e8, _rolling_median(gn_resp_nat, 7), color=C_AMBER, lw=2.2, zorder=4,
             label=f"Natural unweighted ‖∇ L_resp‖₂  (λ=1; P2 med {r_nat_p2:.3f})")

    ax1.plot(e8, gn_tir, color=C_NAVY, alpha=0.22, lw=0.9, zorder=3)
    ax1.plot(e8, _rolling_median(gn_tir, 7), color=C_NAVY, ls="--", lw=2.1, zorder=4,
             label=f"Natural unweighted ‖∇ L_tir‖₂   (λ=1; P2 med {t_p2:.4f})")

    # Visual arrows separating the natural loss-scale gap vs the 5x multiplier
    ax1.annotate(
        "", xy=(115, r_nat_p2), xytext=(115, t_p2),
        arrowprops=dict(arrowstyle="<->", color=C_AMBER, lw=1.6), zorder=6,
    )
    ax1.text(117.5, np.sqrt(r_nat_p2 * t_p2),
             f"Natural gap\n~{nat_ratio_p2:.0f}× at λ=1",
             va="center", ha="left", fontsize=8.1, fontweight="bold", color="#B45309",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF6E4", edgecolor=C_AMBER, lw=0.8),
             zorder=7)

    ax1.annotate(
        "", xy=(60, r_w_p2 * 0.95), xytext=(60, r_nat_p2 * 1.05),
        arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.6), zorder=6,
    )
    ax1.text(62.5, np.sqrt(r_w_p2 * r_nat_p2),
             "5× from\nλ_resp = 5.0",
             va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.8),
             zorder=7)

    ax1.text(22, 1.05, "Phase II (ep 20:\np_virtual 0.1 → 0.5)",
             fontsize=7.9, color="#334155", va="top")

    ax1.set_yscale("log")
    ax1.set_xlim(0, 149)
    ax1.set_ylim(3e-5, 1.6)
    ax1.set_xlabel("Training epoch (logged via --grad_balance_freq 50 on shared latents z_tir)")
    ax1.set_ylabel("L2 gradient norm at shared thermal latents z_tir")
    ax1.grid(True, which="major", color=C_LGRAY, lw=0.7, zorder=0)
    ax1.set_title("A. Natural unweighted vs. weighted gradient magnitudes (7-ep med)", pad=10)
    ax1.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel B: Grouped log bars (Phase I vs Phase II medians) ---
    phases = ["Phase I\n(epochs 0–19;\n90% Mode 2)", "Phase II\n(epochs 20–149;\n50% Mode 1)"]
    x = np.arange(len(phases))
    w = 0.24

    v_tir = [t_p1, t_p2]
    v_nat = [r_nat_p1, r_nat_p2]
    v_w = [r_w_p1, r_w_p2]

    ax2.bar(x - w, v_tir, width=w, color=C_NAVY, edgecolor="#0F172A", lw=0.7,
            label="L_tir (pixel MSE, λ=1)", zorder=3)
    ax2.bar(x, v_nat, width=w, color=C_AMBER, edgecolor="#0F172A", lw=0.7,
            label="L_resp (composite, λ=1)", zorder=3)
    ax2.bar(x + w, v_w, width=w, color=C_TEAL, edgecolor="#0F172A", lw=0.7,
            label="5.0 · L_resp (applied)", zorder=3)

    for i in range(2):
        ax2.text(x[i] - w, v_tir[i] * 1.22, f"{v_tir[i]:.1e}",
                 ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_NAVY)
        ax2.text(x[i], v_nat[i] * 1.22, f"{v_nat[i]:.1e}",
                 ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#B45309")
        ax2.text(x[i] + w, v_w[i] * 1.22, f"{v_w[i]:.2f}",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_TEAL)

    ax2.text(
        0.5, 0.04,
        f"Even at equal weight (λ = 1.0):\n"
        f"• Phase I:  ‖∇ L_resp‖ / ‖∇ L_tir‖ ≈ {nat_ratio_p1:.0f}×\n"
        f"• Phase II: ‖∇ L_resp‖ / ‖∇ L_tir‖ ≈ {nat_ratio_p2:.0f}×\n"
        f"→ Pixel MSE & composite waveform loss live on\n"
        f"   different natural scales, so λ_resp must be explicit.",
        transform=ax2.transAxes, ha="center", va="bottom", fontsize=7.9, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
        zorder=6,
    )

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(phases, fontsize=8.8)
    ax2.set_ylabel("Median L2 gradient norm at z_tir (log scale)")
    ax2.set_ylim(2e-6, 1.8)
    ax2.grid(axis="y", which="major", color=C_LGRAY, lw=0.7, zorder=0)
    ax2.set_title("B. Phase-I & Phase-II median gradient scales", pad=10)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(rect=[0, 0.025, 1, 0.93])
    fig.text(
        0.5, 0.006,
        "Source: ADR-008 Fold-0 logs (adr008_2stream_fold0; multimae.py:1261-1269). Unweighted ‖∇ L_resp‖₂ = grad_norm_resp / 5.0 is exact by gradient linearity.",
        ha="center", fontsize=7.6, color=C_GRAY,
    )
    out = OUT_DIR / "adr008_natural_loss_grad_scales.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def _parse_val_objective_logs(needle: str) -> dict:
    """Parse validation `[val] epoch E:` + `[val]   objective  align_active=... loss_align=...`."""
    rows = {}
    log_glob = str(REPO_ROOT / "code" / "logs" / "adr001_pretrain_*.out")
    pat = re.compile(
        r"\[val\] epoch (\d+):.*?\n(?:.*?\n){0,4}?\[val\]\s+objective\s+"
        r"align_active=([0-9.]+)\s+loss_align=([0-9.]+)"
    )
    for p in sorted(glob.glob(log_glob)):
        txt = Path(p).read_text(encoding="utf-8", errors="ignore")
        if needle not in txt:
            continue
        for m in pat.finditer(txt):
            rows[int(m.group(1))] = {
                "align_active": float(m.group(2)),
                "loss_align": float(m.group(3)),
            }
    return rows


def make_infonce_curve():
    """Plot ADR-008 symmetric InfoNCE loss & Mode-2 gating across all 150 Fold-0 epochs."""
    a8 = _parse_pretrain_logs("adr008_2stream_fold0")
    v8 = _parse_val_objective_logs("adr008_2stream_fold0")
    if not a8:
        print("skipping infonce_curve: ADR-008 pretrain logs not found")
        return

    ep_tr = np.array(sorted(a8.keys()))
    la_tr = np.array([a8[e]["loss_align"] for e in ep_tr], dtype=np.float64)
    aa_tr = np.array([a8[e]["align_active"] for e in ep_tr], dtype=np.float64)
    # True per-Mode-2-batch InfoNCE loss (removing the 0-padding from Mode-1 steps)
    la_tr_m2 = la_tr / np.clip(aa_tr, 1e-6, None)

    ep_va = np.array(sorted(v8.keys()))
    la_va = np.array([v8[e]["loss_align"] for e in ep_va], dtype=np.float64)
    aa_va = np.array([v8[e]["align_active"] for e in ep_va], dtype=np.float64)
    la_va_m2 = la_va / np.clip(aa_va, 1e-6, None)

    fig = plt.figure(figsize=(13.6, 5.8))
    fig.suptitle(
        "ADR-008 Symmetric InfoNCE Loss Across 150 Pre-Training Epochs (Fold-0, λ_align = 0.5, τ = 0.07)",
        fontsize=12.6, fontweight="bold", y=0.975,
    )
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.05], height_ratios=[1.35, 0.85],
                          left=0.065, right=0.98, top=0.87, bottom=0.11, wspace=0.24, hspace=0.38)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2_top = fig.add_subplot(gs[0, 1])
    ax2_bot = fig.add_subplot(gs[1, 1])

    # --- Panel A: Linear-scale Mode-2-active InfoNCE loss (train vs val) ---
    ln64 = float(np.log(64))
    ln16 = float(np.log(16))

    ax1.axhline(ln64, color=C_TEAL, ls=":", lw=1.1, zorder=2)
    ax1.axhline(ln16, color=C_AMBER, ls=":", lw=1.1, zorder=2)
    ax1.axvline(20, color="#475569", ls="-.", lw=1.0, zorder=2)

    ax1.plot(ep_tr, la_tr_m2, color=C_TEAL, lw=2.2, zorder=4,
             label=f"Train (Mode-2 active, B_eff=64): {la_tr_m2[0]:.2f} → {la_tr_m2[-1]:.3f}")
    ax1.plot(ep_va, la_va_m2, color=C_AMBER, lw=2.0, marker="o", markersize=4.0, zorder=5,
             label=f"Val (unseen 14 subj, B=16): {la_va_m2[0]:.2f} → {la_va_m2[-1]:.3f}")

    ax1.text(147, ln64 + 0.08, "Train random chance: ln(64) = 4.16",
             ha="right", va="bottom", fontsize=7.9, color=C_TEAL, fontweight="bold")
    ax1.text(147, ln16 + 0.08, "Val random chance: ln(16) = 2.77 (no DDP gather)",
             ha="right", va="bottom", fontsize=7.9, color="#B45309", fontweight="bold")
    ax1.text(22, 3.60, "Phase II\n(ep 20)", fontsize=8.0, color="#334155", va="top")

    ax1.annotate(
        "Rapid alignment in epochs 0–19:\nstarts at chance (~4.18 / 2.76),\ndrops >95% before Phase II",
        xy=(14, la_tr_m2[14]), xytext=(42, 1.55),
        fontsize=8.1, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor=C_TEAL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax1.set_xlim(0, 149)
    ax1.set_ylim(-0.08, 4.55)
    ax1.set_xlabel("Training epoch")
    ax1.set_ylabel("Mode-2-active InfoNCE loss  (loss_align / align_active)")
    ax1.grid(True, color=C_LGRAY, lw=0.7, zorder=0)
    ax1.set_title("A. InfoNCE convergence from random chance to near-zero (linear)", pad=10)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.9,
               frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel B (top): Log-scale zoom showing late-epoch convergence & zero overfitting ---
    ax2_top.axvline(20, color="#475569", ls="-.", lw=0.95, zorder=2)
    ax2_top.plot(ep_tr, la_tr_m2, color=C_TEAL, lw=2.0, zorder=4,
                 label="Train Mode-2 active (ep149: 0.032)")
    ax2_top.plot(ep_tr, la_tr, color=C_TEAL, ls="--", lw=1.3, alpha=0.65, zorder=3,
                 label="Train epoch-mean raw (incl. Mode-1 zeros: 0.015)")
    ax2_top.plot(ep_va, la_va_m2, color=C_AMBER, lw=1.9, marker="o", markersize=3.5, zorder=5,
                 label="Val Mode-2 active (ep149: 0.022)")

    ax2_top.set_yscale("log")
    ax2_top.set_xlim(0, 149)
    ax2_top.set_ylim(0.008, 8.0)
    ax2_top.set_ylabel("InfoNCE loss (log)")
    ax2_top.grid(True, which="major", color=C_LGRAY, lw=0.7, zorder=0)
    ax2_top.set_title("B. Log-scale convergence (unseen val tracks train closely)", pad=8)
    ax2_top.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel C (bottom): Mode-2 gating share (align_active) ---
    ax2_bot.axvline(20, color="#475569", ls="-.", lw=0.95, zorder=2)
    ax2_bot.plot(ep_tr, aa_tr * 100.0, color=C_BLUE, lw=1.8, zorder=4,
                 label="Train align_active (% Mode-2 batches)")
    ax2_bot.plot(ep_va, aa_va * 100.0, color=C_AMBER, lw=1.7, ls="--", marker="s", markersize=3.2,
                 zorder=5, label="Val align_active (deterministic draw)")
    ax2_bot.axhline(90.0, color="#94A3B8", ls=":", lw=0.9)
    ax2_bot.axhline(50.0, color="#94A3B8", ls=":", lw=0.9)

    ax2_bot.set_xlim(0, 149)
    ax2_bot.set_ylim(30, 108)
    ax2_bot.set_xlabel("Training epoch")
    ax2_bot.set_ylabel("Active steps (%)")
    ax2_bot.grid(True, color=C_LGRAY, lw=0.7, zorder=0)
    ax2_bot.set_title("C. Strict Mode-2 gating (90% Phase I → 50% Phase II)", pad=8)
    ax2_bot.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    fig.text(
        0.5, 0.014,
        "Source: executed 150-epoch Fold-0 ADR-008 Slurm logs (adr008_2stream_fold0). Val uses local B=16 without DDP all-gather (drop_last=False safety).",
        ha="center", fontsize=7.6, color=C_GRAY,
    )
    out = OUT_DIR / "adr008_infonce_loss_fold0.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def make_infonce_ablation():
    """Plot EXP-20261129-03 3-arm Fold-0 decomposition: P0 -> I0 (no InfoNCE) -> A0 (full ADR-008)."""
    art_dir = REPO_ROOT / "code" / "notes" / "eval" / "baselines" / "tir_resp" / "artifacts"
    pair_path = art_dir / "adr008_vs_no_infonce_paired_fold0.json"
    if not pair_path.exists():
        print("skipping infonce_ablation: paired artifact not found")
        return
    paired = json.loads(pair_path.read_text(encoding="utf-8"))

    # Load exact subject medians & 95% CIs from archived summary JSONs
    def load_subj(fname):
        d = json.loads((art_dir / fname).read_text(encoding="utf-8"))
        if "subject_summary" in d:
            r = d["subject_summary"]["r_masked"]
            return r["median"], r["ci95"][0], r["ci95"][1]
        # Fallback for older ADR-008/007 summaries
        r = d["subject_level"]["r_masked"]
        return r["median"], r["ci95"][0], r["ci95"][1]

    # Exact values from archived eval docs/JSONs (27 test subjects, 1,742 clips, 5 draws)
    # P0 (ADR-007 pure MSE), I0 (ADR-008 w/o InfoNCE), A0 (ADR-008 full)
    p0_200 = (0.2266, 0.1664, 0.2979)
    p0_900 = (0.2887, 0.2000, 0.4040)

    i0_200 = load_subj("adr008_no_infonce_mode1_fold0_summary.json")
    i0_900 = load_subj("adr008_no_infonce_remote_sensing_fold0_summary.json")

    a0_200 = (0.3256, 0.2444, 0.4061)
    a0_900 = (0.3819, 0.2731, 0.5349)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.4), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )
    fig.suptitle(
        "InfoNCE Ablation (Fold-0, 27 Unseen Test Subjects): InfoNCE Drives 61–75% of ADR-008's Correlation Gain",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    # --- Panel A: 3-arm progression across TIR-200 and TIR-900 ---
    groups = ["Mode-1 TIR-200\n(200/0 budget)", "Remote Sensing TIR-900\n(900/0 full TIR)"]
    x = np.arange(len(groups))
    w = 0.23

    p0_vals = [p0_200, p0_900]
    i0_vals = [i0_200, i0_900]
    a0_vals = [a0_200, a0_900]

    def plot_bars(offset, vals, color, label):
        meds = [v[0] for v in vals]
        yerr_lo = [max(0.0, v[0] - v[1]) for v in vals]
        yerr_hi = [max(0.0, v[2] - v[0]) for v in vals]
        bars = ax1.bar(
            x + offset, meds, width=w, color=color, edgecolor="white", lw=0.8,
            yerr=[yerr_lo, yerr_hi], capsize=3.5,
            error_kw=dict(ecolor="#334155", lw=1.0, capthick=1.0),
            label=label, zorder=3,
        )
        for idx, (bar, v) in enumerate(zip(bars, vals)):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0, v[2] + 0.014,
                f"+{v[0]:.3f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#1E293B",
            )

    plot_bars(-w, p0_vals, "#94A3B8", "P0: Pure MSE (λ_resp=0.5, λ_align=0)")
    plot_bars(0.0, i0_vals, C_AMBER, "I0: Composite only (λ_resp=5.0, λ_align=0)")
    plot_bars(+w, a0_vals, C_TEAL, "A0: Full ADR-008 (λ_resp=5.0, λ_align=0.5)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.8)
    ax1.set_ylabel("Subject-median masked Pearson r (95% bootstrap CI)")
    ax1.set_ylim(0.0, 0.72)
    ax1.grid(axis="y", color=C_LGRAY, lw=0.7, zorder=0)
    ax1.set_title("A. Held-out zero-shot sensing across all three arms", pad=10)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.96)

    # --- Panel B: Stacked clip-paired correlation gain decomposition (I0-P0 vs A0-I0) ---
    c200_ip = paired["I0_minus_P0"]["mode1"]["r_masked"]
    c200_ai = paired["A0_minus_I0"]["mode1"]["r_masked"]
    c900_ip = paired["I0_minus_P0"]["remote_sensing"]["r_masked"]
    c900_ai = paired["A0_minus_I0"]["remote_sensing"]["r_masked"]

    bx = np.arange(2)
    bw = 0.44
    g_comp = [c200_ip["clip_mean_delta"], c900_ip["clip_mean_delta"]]
    g_nce = [c200_ai["clip_mean_delta"], c900_ai["clip_mean_delta"]]
    totals = [g_comp[i] + g_nce[i] for i in range(2)]

    ax2.bar(
        bx, g_comp, width=bw, color=C_AMBER, edgecolor="white", lw=0.9, zorder=3,
        label="Composite + λ_resp=5 (I0 − P0)",
    )
    ax2.bar(
        bx, g_nce, width=bw, bottom=g_comp, color=C_TEAL, edgecolor="white", lw=0.9, zorder=3,
        label="Pure InfoNCE (A0 − I0)",
    )

    shares = [100.0 * g_nce[i] / totals[i] for i in range(2)]
    t_nce = [c200_ai["t"], c900_ai["t"]]
    sw_nce = [(c200_ai["subj_b_wins"], c200_ai["subj_n"]), (c900_ai["subj_b_wins"], c900_ai["subj_n"])]
    smed_nce = [c200_ai["subj_median_delta"], c900_ai["subj_median_delta"]]

    for i in range(2):
        # Segment labels inside bars
        ax2.text(
            bx[i], g_comp[i] / 2.0,
            f"+{g_comp[i]:.4f} ({100.0 - shares[i]:.0f}%)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="white",
        )
        ax2.text(
            bx[i], g_comp[i] + g_nce[i] / 2.0,
            f"+{g_nce[i]:.4f}\n({shares[i]:.0f}% share)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="white",
        )
        # Total + statistical callout above bar
        ax2.text(
            bx[i], totals[i] + 0.004,
            f"Total Δ = +{totals[i]:.4f}\nInfoNCE: t = +{t_nce[i]:.1f}\n{sw_nce[i][0]}/{sw_nce[i][1]} subj (med +{smed_nce[i]:.3f})",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_NAVY,
        )

    ax2.text(
        0.5, 0.97,
        "Complementary roles:\n"
        "• Composite L_resp (P0→I0): cuts rate error (5.8→4.6 / 5.5→3.7 bpm)\n"
        "• InfoNCE (I0→A0): drives correlation & pushes TIR-200 MSE < 1.0 (1.06→0.98)\n"
        "  with zero visual penalty (mse_tir: 0.787 → 0.769)",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.5, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
        zorder=6,
    )

    ax2.set_xticks(bx)
    ax2.set_xticklabels(["Mode-1 TIR-200\n(200/0)", "Remote Sensing TIR-900\n(900/0)"], fontsize=9.0)
    ax2.set_ylabel("Clip-paired mean Δ r_masked over pure MSE (P0)")
    ax2.set_ylim(0.0, 0.245)
    ax2.grid(axis="y", color=C_LGRAY, lw=0.7, zorder=0)
    ax2.set_title("B. Gain decomposition: Composite vs. InfoNCE", pad=10)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, 0.74), ncol=2,
        fontsize=7.5, frameon=True, facecolor="white", framealpha=0.96,
    )

    fig.tight_layout(rect=[0, 0.025, 1, 0.93])
    fig.text(
        0.5, 0.006,
        "Source: Fold-0 test probes (27 subjects, 1,742 clip-aligned clips × 5 draws) from EXP-20261128-01 (P0), EXP-20261129-03 (I0), and ADR-008 (A0). Stage-3 Gate G4 pending.",
        ha="center", fontsize=7.5, color=C_GRAY,
    )
    out = OUT_DIR / "adr008_infonce_ablation_fold0.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def make_2stream_collapse_fix():
    """Plot 2-stream Pure MSE (P0) vs 2-stream ADR-008 (A0) showing how ADR-008 fixes
    Pure-MSE's flat-zero MSE floor failure, TIR-900 amplitude damping, and noise-floor subjects."""
    art_dir = REPO_ROOT / "code" / "notes" / "eval" / "baselines" / "tir_resp" / "artifacts"
    p0_200 = json.loads((art_dir / "adr007_mode1_fold0_summary.json").read_text(encoding="utf-8"))
    a0_200 = json.loads((art_dir / "mode1_pretext_fold0_summary.json").read_text(encoding="utf-8"))
    p0_900 = json.loads((art_dir / "adr007_remote_sensing_fold0_summary.json").read_text(encoding="utf-8"))
    a0_900 = json.loads((art_dir / "remote_sensing_fold0_summary.json").read_text(encoding="utf-8"))

    def to_sub_map(doc):
        return {row["subject"]: row for row in doc["subject_aggregate"]["per_subject"]}

    m_p0_200, m_a0_200 = to_sub_map(p0_200), to_sub_map(a0_200)
    m_p0_900, m_a0_900 = to_sub_map(p0_900), to_sub_map(a0_900)
    subs = sorted(set(m_p0_200) & set(m_a0_200) & set(m_p0_900) & set(m_a0_900))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 5.2))
    fig.suptitle(
        "2-Stream Virtual Sensing (Fold-0, n = 27 Unseen Subjects): Fixing Pure-MSE Degradation With ADR-008",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    # --- Panel A: TIR-200 per-subject MSE vs Flat-Zero Floor (1.000) ---
    p0_mse = np.array([m_p0_200[s]["median_mse"] for s in subs], dtype=float)
    a0_mse = np.array([m_a0_200[s]["median_mse"] for s in subs], dtype=float)
    p0_mean_mse = p0_200["summary"]["mse"]["mean"]
    a0_mean_mse = a0_200["summary"]["mse"]["mean"]
    n_p0_beat = int(np.sum(p0_mse < 1.0))
    n_a0_beat = int(np.sum(a0_mse < 1.0))
    n_mse_imp = int(np.sum(a0_mse < p0_mse))

    ax1.axhspan(1.0, 1.85, color="#FEE2E2", alpha=0.45, zorder=0)
    ax1.axhline(1.0, color=C_CORAL, ls="--", lw=1.3, zorder=2)
    ax1.text(
        -0.29, 1.02, "Flat-zero floor\n(MSE = 1.00)", ha="left", va="bottom",
        fontsize=7.3, fontweight="bold", color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
        zorder=7,
    )

    for y0, y1 in zip(p0_mse, a0_mse):
        col = C_TEAL if y1 < y0 else "#CBD5E1"
        alp = 0.50 if y1 < y0 else 0.70
        ax1.plot([0, 1], [y0, y1], color=col, lw=1.1, alpha=alp, zorder=3)
    ax1.scatter(np.zeros(len(subs)), p0_mse, color="#64748B", s=26, zorder=4, edgecolor="white", lw=0.4)
    ax1.scatter(np.ones(len(subs)), a0_mse, color=C_TEAL, s=26, zorder=4, edgecolor="white", lw=0.4)

    # Bold medians
    ax1.scatter([0], [np.median(p0_mse)], marker="D", s=85, color="#475569", edgecolor="black", lw=0.9, zorder=6)
    ax1.scatter([1], [np.median(a0_mse)], marker="D", s=85, color=C_TEAL, edgecolor="black", lw=0.9, zorder=6)
    ax1.plot([0, 1], [np.median(p0_mse), np.median(a0_mse)], color="#0F172A", lw=2.2, zorder=5)

    ax1.text(
        0.5, 0.965,
        f"Mean MSE: {p0_mean_mse:.3f} → {a0_mean_mse:.3f} (< 1.00)\n"
        f"Subjects beating flat zero: {n_p0_beat}/27 → {n_a0_beat}/27\n"
        f"Improved on {n_mse_imp}/27 subjects (t = −24.0)",
        transform=ax1.transAxes, ha="center", va="top", fontsize=7.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD5E1", lw=0.9),
        zorder=8,
    )
    ax1.set_xlim(-0.34, 1.34)
    ax1.set_ylim(0.55, 1.85)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Pure MSE\n(ADR-007)", "Full ADR-008\n(Composite+NCE)"], fontsize=8.6)
    ax1.set_ylabel("Per-subject median MSE (z², lower better)")
    ax1.grid(axis="y", color=C_LGRAY, lw=0.7, zorder=0)
    ax1.set_title("A. Breaking below flat-zero floor (TIR-200)", pad=10)

    # --- Panel B: TIR-900 per-subject Var(y_hat) amplitude recovery ---
    p0_var = np.array([m_p0_900[s]["median_var_hat"] for s in subs], dtype=float)
    a0_var = np.array([m_a0_900[s]["median_var_hat"] for s in subs], dtype=float)
    n_var_imp = int(np.sum(a0_var > p0_var))

    ax2.axhspan(0.0, 0.10, color="#FEE2E2", alpha=0.55, zorder=0)
    ax2.axhline(0.10, color=C_CORAL, ls=":", lw=1.1, zorder=2)
    ax2.text(0.5, 0.03, "Flat-zero collapse (< 0.10)", ha="center", va="bottom",
             fontsize=7.4, fontweight="bold", color=C_CORAL)
    ax2.axhline(0.60, color=C_TEAL, ls="--", lw=1.2, zorder=2)
    ax2.text(
        1.30, 0.58, "Target\n≥ 0.60", ha="right", va="top",
        fontsize=7.3, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
        zorder=7,
    )

    for y0, y1 in zip(p0_var, a0_var):
        col = C_TEAL if y1 > y0 else "#CBD5E1"
        alp = 0.50 if y1 > y0 else 0.70
        ax2.plot([0, 1], [y0, y1], color=col, lw=1.1, alpha=alp, zorder=3)
    ax2.scatter(np.zeros(len(subs)), p0_var, color="#64748B", s=26, zorder=4, edgecolor="white", lw=0.4)
    ax2.scatter(np.ones(len(subs)), a0_var, color=C_TEAL, s=26, zorder=4, edgecolor="white", lw=0.4)

    ax2.scatter([0], [np.median(p0_var)], marker="D", s=85, color="#475569", edgecolor="black", lw=0.9, zorder=6)
    ax2.scatter([1], [np.median(a0_var)], marker="D", s=85, color=C_TEAL, edgecolor="black", lw=0.9, zorder=6)
    ax2.plot([0, 1], [np.median(p0_var), np.median(a0_var)], color="#0F172A", lw=2.2, zorder=5)

    pct_gain = 100.0 * (np.median(a0_var) - np.median(p0_var)) / np.median(p0_var)
    ax2.text(
        0.5, 0.965,
        f"Median Var(ŷ): {np.median(p0_var):.3f} → {np.median(a0_var):.3f} (+{pct_gain:.0f}%)\n"
        f"Higher amplitude on {n_var_imp}/27 subjects\n"
        f"Clears ADR-008 ≥ 0.60 variance target",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD5E1", lw=0.9),
        zorder=8,
    )
    ax2.set_xlim(-0.34, 1.34)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Pure MSE\n(ADR-007)", "Full ADR-008\n(Composite+NCE)"], fontsize=8.6)
    ax2.set_ylabel("Per-subject median Var(ŷ) (target Var(y) = 1.0)")
    ax2.grid(axis="y", color=C_LGRAY, lw=0.7, zorder=0)
    ax2.set_title("B. Recovering damped amplitude (TIR-900)", pad=10)

    # --- Panel C: Noise-floor subjects cut & correlation lift (TIR-200 & TIR-900) ---
    p0_r200 = np.array([m_p0_200[s]["median_r_masked"] for s in subs], dtype=float)
    a0_r200 = np.array([m_a0_200[s]["median_r_masked"] for s in subs], dtype=float)
    p0_r900 = np.array([m_p0_900[s]["median_r_masked"] for s in subs], dtype=float)
    a0_r900 = np.array([m_a0_900[s]["median_r_masked"] for s in subs], dtype=float)

    n_nf_p0_200 = int(np.sum(p0_r200 < 0.10))
    n_nf_a0_200 = int(np.sum(a0_r200 < 0.10))

    ax3.axhspan(0.0, 0.10, color="#FEE2E2", alpha=0.55, zorder=0)
    ax3.axhline(0.10, color=C_CORAL, ls="--", lw=1.1, zorder=2)
    ax3.text(
        0.5, 0.05, "Noise floor\n(< +0.10)", ha="center", va="center",
        fontsize=7.2, fontweight="bold", color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FEF2F2", edgecolor="none", alpha=0.92),
        zorder=6,
    )

    cx = np.arange(2)
    cw = 0.30
    p0_meds = [float(np.median(p0_r200)), float(np.median(p0_r900))]
    a0_meds = [float(np.median(a0_r200)), float(np.median(a0_r900))]
    # Exact 95% CIs from archived summaries
    p0_ci = [(0.1664, 0.2979), (0.2000, 0.4040)]
    a0_ci = [(0.2444, 0.4061), (0.2731, 0.5349)]

    b1 = ax3.bar(
        cx - cw / 2, p0_meds, width=cw, color="#94A3B8", edgecolor="white", lw=0.8,
        yerr=[[p0_meds[i] - p0_ci[i][0] for i in range(2)], [p0_ci[i][1] - p0_meds[i] for i in range(2)]],
        capsize=3.5, error_kw=dict(ecolor="#334155", lw=1.0),
        label="Pure MSE (ADR-007)", zorder=3,
    )
    b2 = ax3.bar(
        cx + cw / 2, a0_meds, width=cw, color=C_TEAL, edgecolor="white", lw=0.8,
        yerr=[[a0_meds[i] - a0_ci[i][0] for i in range(2)], [a0_ci[i][1] - a0_meds[i] for i in range(2)]],
        capsize=3.5, error_kw=dict(ecolor="#0F172A", lw=1.0),
        label="Full ADR-008", zorder=3,
    )
    for i in range(2):
        ax3.text(cx[i] - cw / 2, p0_ci[i][1] + 0.015, f"+{p0_meds[i]:.3f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#475569")
        ax3.text(cx[i] + cw / 2, a0_ci[i][1] + 0.015, f"+{a0_meds[i]:.3f}",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)

    ax3.text(
        0.5, 0.96,
        f"TIR-200 noise-floor subj (r<0.10): {n_nf_p0_200}/27 → {n_nf_a0_200}/27\n"
        f"Paired Δ r: +0.082 (t=+14.2) / +0.090 (t=+12.7)\n"
        f"TIR-900 rate error: 5.49 → 3.66 bpm",
        transform=ax3.transAxes, ha="center", va="top", fontsize=7.5, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD5E1", lw=0.9),
        zorder=7,
    )
    ax3.set_xlim(-0.55, 1.55)
    ax3.set_ylim(0.0, 0.72)
    ax3.set_xticks(cx)
    ax3.set_xticklabels(["Mode-1 TIR-200\n(200/0)", "Full-TIR TIR-900\n(900/0)"], fontsize=8.6)
    ax3.set_ylabel("Subject-median masked Pearson r (95% CI)")
    ax3.grid(axis="y", color=C_LGRAY, lw=0.7, zorder=0)
    ax3.set_title("C. Lifting correlation & cutting noise floor", pad=10)
    ax3.legend(loc="upper left", bbox_to_anchor=(0.0, 0.75), fontsize=7.6,
               frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.text(
        0.5, 0.010,
        "Note: Literal flat-zero collapse (Var ≈ 0, r ≈ +0.01) occurred in earlier 3-/4-stream pure-MSE runs. In matched 2-stream (ADR-007), pure MSE avoids Var < 0.10\n"
        "but still fails MSE < 1.00 on 22/27 subjects and damps TIR-900 amplitude (Var = 0.40); ADR-008 resolves both. Source: Fold-0 test (27 subj, 1,742 clips × 5 draws).",
        ha="center", fontsize=7.3, color=C_GRAY,
    )
    out = OUT_DIR / "stage2_2stream_collapse_fix_fold0.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_takeaway1()
    make_takeaway2()
    make_takeaway3()
    make_takeaway4()
    make_idea_b_grad_balance()
    make_natural_loss_scales()
    make_infonce_curve()
    make_infonce_ablation()
    make_2stream_collapse_fix()


if __name__ == "__main__":
    main()
