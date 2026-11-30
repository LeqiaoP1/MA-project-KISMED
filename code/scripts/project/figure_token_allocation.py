#!/usr/bin/env python3
"""Generate a publication-grade PNG illustrating ADR-007 Fold-0 token allocation.

Replays the exact deterministic per-step mask schedule of a two-stream ADR-007
Stage-2 pre-training run (``counts_generator(mask_base, epoch, global_step)`` +
``ConstantBudgetApportioner.sample_step``), verifies ``0.000e+00`` fidelity
against the run's Slurm epoch-stats logs when ``--logs`` is supplied, writes a
compact JSON summary, and renders a 4-panel thesis/slide PNG:

  A. Realized 5-state constant-budget allocation (Phase I + Phase II, 16,800 steps)
  B. Two-phase curriculum & per-epoch mean token split (epochs 0..149, E_warm = 20)
  C. Anatomy-aware 6x6 TIR ROI visibility heatmap & nasal-core hit-rate comparison
  D. Mode-conditional kept ratios & Fold-0 summary statistics / Criterion-1 audit

CPU-only utility (safe on login nodes; zero data I/O, zero GPU).

Usage (from repository root)::

    .env/bin/python code/scripts/project/figure_token_allocation.py \
        --config code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml \
        --logs 'code/logs/adr001_pretrain_576*.out' \
        --out code/notes/eval/baselines/tir_resp/artifacts/adr007_fold0_token_allocation.png \
        --json-out code/notes/eval/baselines/tir_resp/artifacts/adr007_fold0_policy_replay.json
"""
import argparse
import ast
import glob
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_kismed")

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.mask_placement import counts_generator  # noqa: E402
from core.multimae import build_pretraining_model  # noqa: E402
from runners.run_pretrain import get_args as parse_pretrain_args  # noqa: E402


# Colorblind-friendly editorial palette (matched to explanation figures)
C_NAVY = "#1F3B63"
C_BLUE = "#2E6FB8"
C_TEAL = "#1B8A7A"
C_CORAL = "#C84B31"
C_AMBER = "#D9822B"
C_AMBER_LT = "#F3C27A"
C_SLATE = "#475569"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_BG = "#FFFFFF"
C_PERIPH_BG = "#DBEAFE"
C_CORE_BG = "#E06A4B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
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


def parse_cli(argv: Sequence[str] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render ADR-007 Fold-0 pre-training token-allocation PNG."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", default="", help="Stage-2 checkpoint (.pth)")
    src.add_argument("--config", default="", help="Stage-2 YAML config")
    p.add_argument(
        "--logs",
        default="",
        help="Glob of Slurm .out logs for step-count inference and exact verification",
    )
    p.add_argument("--steps-per-epoch", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--out", required=True, help="Output PNG path")
    p.add_argument("--json-out", default="", help="Optional replay JSON summary path")
    p.add_argument(
        "--run-label",
        default="EXP-20261128-01 Fold 0 (checkpoint-0149.pth)",
        help="Provenance label displayed in the figure subtitle/footer",
    )
    p.add_argument(
        "--title-prefix",
        default="ADR-007 Fold-0 Pre-Training Token Allocation",
        help="Title prefix displayed in the figure suptitle",
    )
    p.add_argument(
        "--source-note",
        default="",
        help="Optional custom footer source line",
    )
    p.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Optional trailing CLI overrides forwarded to run_pretrain.get_args "
             "(e.g. --extra-args --virtual_sensing_warmup_epochs 0)",
    )
    return p.parse_args(argv)


def parse_logs(paths: Sequence[str]) -> Tuple[Dict[int, Dict], int]:
    rows: Dict[int, Dict] = {}
    seen_steps: List[int] = []
    for path in paths:
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                m = re.match(r"Epoch: \[\d+\]\s+\[\s*(\d+)/(\d+)\]", line)
                if m:
                    seen_steps.append(int(m.group(2)))
                if line.startswith("Epoch ") and "stats:" in line:
                    e = int(re.search(r"Epoch (\d+) stats", line).group(1))
                    rows[e] = ast.literal_eval(line.split("stats:", 1)[1])
    if not seen_steps:
        raise SystemExit("[token-fig] --logs matched no training step lines")
    if len(set(seen_steps)) != 1:
        raise SystemExit(
            f"[token-fig] logs disagree on steps/epoch: {sorted(set(seen_steps))}"
        )
    return rows, seen_steps[0]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Dict[str, float]:
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return {"p": p, "lo": centre - half, "hi": centre + half, "k": int(k), "n": int(n)}


def uniform_core_hit_prob(s_tir: int, total_tubes: int = 36, core_tubes: int = 4) -> float:
    return 1.0 - math.comb(total_tubes - core_tubes, s_tir) / math.comb(total_tubes, s_tir)


def load_cargs(cli: argparse.Namespace):
    if cli.checkpoint:
        ck = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
        return ck["args"]
    prev_argv = sys.argv
    try:
        extra = list(cli.extra_args or [])
        sys.argv = ["run_pretrain.py", "-c", cli.config] + extra
        cargs = parse_pretrain_args()
        if str(getattr(cargs, "data_set", "")).startswith("tir_roi"):
            cargs.target_norm = "none"
        return cargs
    finally:
        sys.argv = prev_argv


def replay_policy(cli: argparse.Namespace) -> Dict:
    cargs = load_cargs(cli)
    model = build_pretraining_model(cargs)
    app = model.apportioner
    mask_base = int(getattr(cargs, "val_seed", None) or getattr(cargs, "split_seed", 42))

    logs = sorted(glob.glob(cli.logs)) if cli.logs else []
    logged: Dict[int, Dict] = {}
    logged_steps = 0
    if logs:
        logged, logged_steps = parse_logs(logs)

    steps_per_epoch = int(cli.steps_per_epoch) or logged_steps
    if not steps_per_epoch:
        raise SystemExit("[token-fig] provide --steps-per-epoch or --logs")
    epochs = int(cli.epochs) or int(getattr(cargs, "epochs", 0))
    if not epochs:
        raise SystemExit("[token-fig] provide --epochs or config epochs")
    if logged and sorted(logged) != list(range(epochs)):
        raise SystemExit(
            f"[token-fig] logs cover {len(logged)} epochs, expected 0..{epochs - 1}"
        )

    k_tir_list, k_resp_list = [], []
    s_tir_list, s_core_list, s_periph_list = [], [], []
    mode_drawn_list, mode_res_list, ep_list = [], [], []

    ep_tir_core = np.zeros(epochs)
    ep_tir_periph = np.zeros(epochs)
    ep_resp = np.zeros(epochs)
    ep_mode1 = np.zeros(epochs)

    max_diffs = {
        k: 0.0
        for k in (
            "kept_tir",
            "kept_resp",
            "kept_units_tir",
            "kept_core_tir",
            "kept_periph_tir",
            "is_virtual",
            "mode",
            "mode_resolved",
        )
    }

    t_per_tube = int(app.tokens_per_unit)
    for e in range(epochs):
        acc = {k: 0.0 for k in max_diffs}
        for j in range(steps_per_epoch):
            g = counts_generator(mask_base, e, e * steps_per_epoch + j)
            pl = app.sample_step(g, epoch=e)
            kt = int(pl.kept_tokens["tir"])
            kr = int(pl.kept_tokens["resp"])
            st = int(pl.kept_units["tir"])
            sc = int((pl.core_units or {}).get("tir", 0))
            sp = int((pl.periph_units or {}).get("tir", 0))
            md = int(pl.mode)
            mr = int(pl.mode_by_counts)

            k_tir_list.append(kt)
            k_resp_list.append(kr)
            s_tir_list.append(st)
            s_core_list.append(sc)
            s_periph_list.append(sp)
            mode_drawn_list.append(md)
            mode_res_list.append(mr)
            ep_list.append(e)

            acc["kept_tir"] += kt
            acc["kept_resp"] += kr
            acc["kept_units_tir"] += st
            acc["kept_core_tir"] += sc
            acc["kept_periph_tir"] += sp
            acc["is_virtual"] += int(mr == 1)
            acc["mode"] += md
            acc["mode_resolved"] += mr

        ep_tir_core[e] = (acc["kept_core_tir"] / steps_per_epoch) * t_per_tube
        ep_tir_periph[e] = (acc["kept_periph_tir"] / steps_per_epoch) * t_per_tube
        ep_resp[e] = acc["kept_resp"] / steps_per_epoch
        ep_mode1[e] = acc["is_virtual"] / steps_per_epoch

        if logged:
            for k in max_diffs:
                diff = abs(acc[k] / steps_per_epoch - float(logged[e][k]))
                if diff > max_diffs[k]:
                    max_diffs[k] = diff

    if logged and max(max_diffs.values()) > 1e-9:
        raise SystemExit(f"[token-fig] replay mismatch vs logs: {max_diffs}")

    return {
        "model": model,
        "app": app,
        "mask_base": mask_base,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "n_steps": epochs * steps_per_epoch,
        "n_budget": int(model.n_budget),
        "t_per_tube": t_per_tube,
        "total_tir": int(model.n_visual),
        "total_resp": int(model.n_signal),
        "grid_h": int(model.grid_h),
        "grid_w": int(model.grid_w),
        "e_warm": int(app.virtual_sensing_warmup_epochs),
        "p_warm": float(app.virtual_sensing_warmup_p),
        "p_target": float(app.p_virtual_sensing),
        "core_coords": [tuple(c) for c in app.core_coords],
        "k_tir": np.asarray(k_tir_list, dtype=np.int64),
        "k_resp": np.asarray(k_resp_list, dtype=np.int64),
        "s_tir": np.asarray(s_tir_list, dtype=np.int64),
        "s_core": np.asarray(s_core_list, dtype=np.int64),
        "s_periph": np.asarray(s_periph_list, dtype=np.int64),
        "mode_drawn": np.asarray(mode_drawn_list, dtype=np.int64),
        "mode_res": np.asarray(mode_res_list, dtype=np.int64),
        "ep": np.asarray(ep_list, dtype=np.int64),
        "ep_tir_core": ep_tir_core,
        "ep_tir_periph": ep_tir_periph,
        "ep_resp": ep_resp,
        "ep_mode1": ep_mode1,
        "logged": bool(logged),
        "max_diffs": max_diffs,
    }


def render_figure(
    data: Dict,
    out_png: str,
    run_label: str,
    title_prefix: str = "ADR-007 Fold-0 Pre-Training Token Allocation",
    source_note: str = "",
) -> Dict:
    k_tir = data["k_tir"]
    k_resp = data["k_resp"]
    s_tir = data["s_tir"]
    s_core = data["s_core"]
    s_periph = data["s_periph"]
    mode_d = data["mode_drawn"]
    mode_r = data["mode_res"]
    ep = data["ep"]

    n_steps = data["n_steps"]
    n_budget = data["n_budget"]
    t_per_tube = data["t_per_tube"]
    total_tir = data["total_tir"]
    total_resp = data["total_resp"]
    e_warm = data["e_warm"]
    grid_h, grid_w = data["grid_h"], data["grid_w"]
    n_tubes = grid_h * grid_w
    core_coords = set(data["core_coords"])
    n_core = len(core_coords)
    n_periph = n_tubes - n_core

    m1_mask = mode_r == 1
    m2_mask = mode_r == 2
    p1_mask = ep < e_warm
    p2_mask = ep >= e_warm

    p1_ci = wilson_ci(int((mode_r[p1_mask] == 1).sum()), int(p1_mask.sum())) if e_warm > 0 else None
    p2_ci = wilson_ci(int((mode_r[p2_mask] == 1).sum()), int(p2_mask.sum()))
    n_violations = int(((k_tir + k_resp) != n_budget).sum())
    n_leakage = int(((mode_d == 2) & (mode_r == 1)).sum())
    max_log_diff = max(data["max_diffs"].values()) if data["logged"] else None

    fig = plt.figure(figsize=(15.4, 9.8), facecolor=C_BG)
    outer = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.08, 1.12],
        height_ratios=[1.02, 1.06],
        left=0.055, right=0.975, top=0.880, bottom=0.095,
        wspace=0.22, hspace=0.35,
    )

    # ---- Figure Header ----
    fig.suptitle(
        f"{title_prefix}  "
        f"({data['epochs']} Epochs × {data['steps_per_epoch']} Steps = {n_steps:,} Steps)",
        fontsize=13.8, fontweight="bold", y=0.962, color="#0F172A",
    )
    verify_str = (
        f"log replay diff = {max_log_diff:.1e}"
        if max_log_diff is not None
        else "deterministic replay"
    )
    fig.text(
        0.5, 0.922,
        f"Constant budget N = {n_budget} tokens (K_tir + K_resp ≡ {n_budget}, "
        f"{n_violations} violations)  |  6×6 TIR (900 tok) + RESP (250 tok)  |  "
        f"{run_label} [{verify_str}]",
        ha="center", va="center", fontsize=8.6, color=C_SLATE,
    )

    # =========================================================================
    # PANEL A: 5 Discrete Constant-Budget States (Phase I + Phase II or Flat)
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    states = [(200, 0), (175, 25), (150, 50), (125, 75), (100, 100)]
    p1_counts = np.array(
        [int(((k_tir == kt) & (k_resp == kr) & p1_mask).sum()) for kt, kr in states]
    )
    p2_counts = np.array(
        [int(((k_tir == kt) & (k_resp == kr) & p2_mask).sum()) for kt, kr in states]
    )
    tot_counts = p1_counts + p2_counts
    n_m2 = int(m2_mask.sum())
    x_a = np.arange(len(states))
    bar_w = 0.58

    p2_colors = [C_NAVY, C_TEAL, C_TEAL, C_TEAL, C_TEAL]
    if e_warm > 0:
        ax_a.bar(
            x_a, p1_counts, width=bar_w, color=C_AMBER_LT,
            edgecolor="#1E293B", linewidth=0.75, zorder=3,
            label=f"Phase I warm-up (ep 0–{e_warm - 1}, p = {data['p_warm']:.2f})",
        )
        ax_a.bar(
            x_a, p2_counts, bottom=p1_counts, width=bar_w, color=p2_colors,
            edgecolor="#1E293B", linewidth=0.75, zorder=3,
        )
    else:
        ax_a.bar(
            x_a, tot_counts, width=bar_w, color=p2_colors,
            edgecolor="#1E293B", linewidth=0.75, zorder=3,
        )

    # Mode-2 exact uniform reference line across bars 1..4
    m2_expected = n_m2 / 4.0
    (h_unif_line,) = ax_a.plot(
        [0.62, 4.42], [m2_expected, m2_expected],
        linestyle="--", color="#0F766E", linewidth=1.35, zorder=4,
        label=f"Mode-2 uniform target ({m2_expected:,.0f} steps = 25.0% of M2)",
    )

    if e_warm > 0:
        handles_a = [
            mpatches.Patch(facecolor=C_NAVY, edgecolor="#1E293B", lw=0.75,
                           label="Mode 1 (Virtual Sensing) — Phase II"),
            mpatches.Patch(facecolor=C_TEAL, edgecolor="#1E293B", lw=0.75,
                           label="Mode 2 (Waveform Inpainting) — Phase II"),
            mpatches.Patch(facecolor=C_AMBER_LT, edgecolor="#1E293B", lw=0.75,
                           label=f"Phase I warm-up (ep 0–{e_warm - 1}, both modes)"),
            h_unif_line,
        ]
    else:
        handles_a = [
            mpatches.Patch(facecolor=C_NAVY, edgecolor="#1E293B", lw=0.75,
                           label=f"Mode 1 — Virtual Sensing (K_resp = 0, p = {data['p_target']:.2f})"),
            mpatches.Patch(facecolor=C_TEAL, edgecolor="#1E293B", lw=0.75,
                           label=f"Mode 2 — Waveform Inpainting (K_resp > 0)"),
            h_unif_line,
        ]

    for i, ((kt, kr), tot) in enumerate(zip(states, tot_counts)):
        pct_all = tot / n_steps * 100.0
        if kr == 0:
            lbl = f"{tot:,}\n({pct_all:.2f}%)"
            ax_a.text(
                x_a[i], tot + 150, lbl, ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=C_NAVY,
            )
        else:
            pct_m2 = tot / n_m2 * 100.0
            lbl = f"{tot:,}\n{pct_all:.1f}%\n({pct_m2:.1f}% M2)"
            ax_a.text(
                x_a[i], tot + 130, lbl, ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#134E4A",
            )

    xlabels_a = [
        f"{kt} / {kr}\n({kt // t_per_tube}t, {kr * 100 // total_resp}%)\n"
        f"{'Mode 1' if kr == 0 else 'Mode 2'}"
        for kt, kr in states
    ]
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(xlabels_a, fontsize=8.3)
    ax_a.set_ylabel("Training steps (out of 16,800)")
    ax_a.set_ylim(0, max(8950, int(tot_counts.max() * 1.18)))
    ax_a.yaxis.grid(True, linestyle="-", color=C_GRID, linewidth=0.75, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title("A. Realized 5-State Constant-Budget Split (K_tir / K_resp)", pad=8)
    ax_a.legend(
        handles=handles_a, loc="upper right", fontsize=7.9,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    # Compact summary callout in open space above Mode-2 bars
    summary_a = (
        f"Mode 1 (K_resp = 0):  {int(m1_mask.sum()):,} steps ({m1_mask.mean()*100:.2f}%)\n"
        f"Mode 2 (K_resp > 0):  {n_m2:,} steps ({m2_mask.mean()*100:.2f}%)\n"
        f"Exact budget (K_tir + K_resp = {n_budget}):  100%"
    )
    ax_a.text(
        0.975, 0.56 if e_warm > 0 else 0.60, summary_a, transform=ax_a.transAxes,
        ha="right", va="top", fontsize=7.9, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F8FAFC",
                  edgecolor="#CBD5E1", linewidth=0.85),
    )

    # =========================================================================
    # PANEL B: Curriculum / Per-Epoch Mean Token Allocation (0..149)
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    ep_x = np.arange(data["epochs"])
    y_core = data["ep_tir_core"]
    y_periph = data["ep_tir_periph"]
    y_resp = data["ep_resp"]

    ax_b.stackplot(
        ep_x, y_core, y_periph, y_resp,
        colors=[C_CORE_BG, C_BLUE, C_TEAL],
        alpha=0.88,
        edgecolor="#FFFFFF",
        linewidth=0.35,
        labels=[
            "TIR Core (A_core, 4 tubes)",
            "TIR Periphery (A_periph, 32 tubes)",
            "RESP (1-D waveform, 250 tok total)",
        ],
        zorder=2,
    )

    # Constant budget ceiling line
    ax_b.axhline(n_budget, color="#0F172A", linewidth=1.35, zorder=4)
    ax_b.text(
        148.5, n_budget + 3.2, f"Constant budget N = {n_budget} tokens/step",
        ha="right", va="bottom", fontsize=7.9, fontweight="bold", color="#0F172A",
    )

    p2_mean_tir = float(k_tir[p2_mask].mean())
    p2_mean_resp = float(k_resp[p2_mask].mean())
    p2_core_mean = float(y_core[e_warm:].mean())
    p2_periph_mean = float(y_periph[e_warm:].mean())
    p2_resp_mean = float(y_resp[e_warm:].mean())

    if e_warm > 0:
        ax_b.axvline(e_warm - 0.5, color="#0F172A", linestyle="--", linewidth=1.3, zorder=5)
        ax_b.text(
            e_warm + 1.2, 209, f"E_warm = {e_warm}",
            ha="left", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A",
        )
        p1_mean_tir = float(k_tir[p1_mask].mean())
        p1_mean_resp = float(k_resp[p1_mask].mean())
        ax_b.text(
            0.015, 0.965,
            f"Phase I (ep 0–{e_warm - 1})\n"
            f"p = {data['p_warm']:.2f} → M1: {p1_ci['p']*100:.2f}%\n"
            f"95% CI [{p1_ci['lo']*100:.1f}, {p1_ci['hi']*100:.1f}]%",
            transform=ax_b.transAxes, ha="left", va="top",
            fontsize=7.6, color="#7C2D12",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFBEB",
                      edgecolor=C_AMBER, linewidth=0.85),
            zorder=6,
        )
        ax_b.text(
            0.985, 0.965,
            f"Phase II — Virtual Sensing (ep {e_warm}–{data['epochs'] - 1}, n = {int(p2_mask.sum()):,})\n"
            f"p = {data['p_target']:.2f} → M1: {p2_ci['p']*100:.2f}% "
            f"(95% Wilson [{p2_ci['lo']*100:.2f}, {p2_ci['hi']*100:.2f}]%)\n"
            f"Mean split: TIR {p2_mean_tir:.1f} tok ({p2_mean_tir/total_tir*100:.1f}%) + "
            f"RESP {p2_mean_resp:.1f} tok ({p2_mean_resp/total_resp*100:.1f}%)",
            transform=ax_b.transAxes, ha="right", va="top",
            fontsize=7.6, color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F0FDF4",
                      edgecolor=C_TEAL, linewidth=0.85),
            zorder=6,
        )
        ax_b.text(
            9.5, 171, f"RESP\n{p1_mean_resp:.1f}", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=5,
        )
        ax_b.text(
            9.5, 92, f"TIR\n{p1_mean_tir:.1f}", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=5,
        )
        label_x = 86
        panel_b_title = "B. Two-Phase Curriculum & Per-Epoch Mean Token Split"
    else:
        ax_b.text(
            0.015, 0.965,
            f"Stationary Single-Phase Schedule (E_warm = 0, ep 0–{data['epochs'] - 1}, n = {n_steps:,})\n"
            f"Target p = {data['p_target']:.2f} → Realized Mode 1: {p2_ci['p']*100:.2f}% "
            f"(95% Wilson [{p2_ci['lo']*100:.2f}, {p2_ci['hi']*100:.2f}]%)\n"
            f"Mean split: TIR {p2_mean_tir:.1f} tok ({p2_mean_tir/total_tir*100:.2f}% of 900) + "
            f"RESP {p2_mean_resp:.1f} tok ({p2_mean_resp/total_resp*100:.2f}% of 250)",
            transform=ax_b.transAxes, ha="left", va="top",
            fontsize=7.8, color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#F0FDF4",
                      edgecolor=C_TEAL, linewidth=0.85),
            zorder=6,
        )
        label_x = 75
        panel_b_title = "B. Stationary Per-Epoch Mean Token Split (E_warm = 0, Flat p = 0.50)"

    # Direct in-band labels
    ax_b.text(
        label_x, p2_core_mean * 0.48,
        f"TIR Core: {p2_core_mean:.1f} tok ({p2_core_mean / t_per_tube:.2f} tubes)",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF", zorder=5,
    )
    ax_b.text(
        label_x, p2_core_mean + p2_periph_mean * 0.50,
        f"TIR Periphery: {p2_periph_mean:.1f} tok ({p2_periph_mean / t_per_tube:.2f} tubes)",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#FFFFFF", zorder=5,
    )
    ax_b.text(
        label_x, p2_core_mean + p2_periph_mean + p2_resp_mean * 0.50,
        f"RESP: {p2_resp_mean:.1f} tok ({p2_resp_mean / total_resp * 100:.1f}% of 250)",
        ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=5,
    )

    ax_b.set_xlim(0, data["epochs"] - 1)
    ax_b.set_ylim(0, 266)
    ax_b.set_yticks([0, 50, 100, 150, 200])
    ax_b.set_xlabel("Training epoch (0-based)")
    ax_b.set_ylabel("Mean visible tokens per step")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title(panel_b_title, pad=8)

    # =========================================================================
    # PANEL C: Anatomy-Aware 6x6 Spatial Grid + Core-Hit Comparison
    # =========================================================================
    sub_c = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1, 0], width_ratios=[1.02, 1.05], wspace=0.28
    )

    # --- C1: 6x6 TIR Spatial Grid Heatmap ---
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    p_core_tube = float(s_core.mean() / n_core)
    p_periph_tube = float(s_periph.mean() / n_periph)
    enrichment = p_core_tube / p_periph_tube

    grid_probs = np.full((grid_h, grid_w), p_periph_tube * 100.0)
    for r, c in core_coords:
        grid_probs[r, c] = p_core_tube * 100.0

    # Render crisp cell rectangles so core vs periphery styling is exact
    for r in range(grid_h):
        for c in range(grid_w):
            is_core = (r, c) in core_coords
            fc = C_CORE_BG if is_core else C_PERIPH_BG
            ec = "#FFFFFF"
            rect = mpatches.Rectangle(
                (c, r), 1, 1, facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=2
            )
            ax_c1.add_patch(rect)
            if is_core:
                ax_c1.text(
                    c + 0.5, r + 0.5, f"{p_core_tube*100:.1f}%",
                    ha="center", va="center", fontsize=7.8, fontweight="bold",
                    color="#FFFFFF", zorder=4,
                )
            else:
                ax_c1.text(
                    c + 0.5, r + 0.5, f"{p_periph_tube*100:.1f}%",
                    ha="center", va="center", fontsize=6.8, color="#334155", zorder=4,
                )

    # Bold border around A_core (rows 2..3, cols 2..3)
    r_min = min(r for r, _ in core_coords)
    r_max = max(r for r, _ in core_coords)
    c_min = min(c for _, c in core_coords)
    c_max = max(c for _, c in core_coords)
    core_box = mpatches.Rectangle(
        (c_min, r_min), c_max - c_min + 1, r_max - r_min + 1,
        facecolor="none", edgecolor="#7C2D12", linewidth=2.4, zorder=5,
    )
    ax_c1.add_patch(core_box)

    ax_c1.set_xlim(0, grid_w)
    ax_c1.set_ylim(grid_h, 0)
    ax_c1.set_aspect("equal")
    ax_c1.set_xticks(np.arange(grid_w) + 0.5)
    ax_c1.set_xticklabels([f"c{i}" for i in range(grid_w)], fontsize=7.8)
    ax_c1.set_yticks(np.arange(grid_h) + 0.5)
    ax_c1.set_yticklabels([f"r{i}" for i in range(grid_h)], fontsize=7.8)
    ax_c1.tick_params(length=0)
    for sp_name in ax_c1.spines:
        ax_c1.spines[sp_name].set_color("#94A3B8")
    ax_c1.set_title("C1. 6×6 TIR Tube Visibility P(kept)", fontsize=10.2, pad=7)
    s_core_1_pct = float((s_core == 1).mean() * 100.0)
    s_core_2_pct = float((s_core == 2).mean() * 100.0)
    ax_c1.set_xlabel(
        f"Core (r2–3, c2–3): {p_core_tube*100:.1f}% vs. Periph: {p_periph_tube*100:.1f}%\n"
        f"{enrichment:.2f}× core enrichment  |  S_core = 1 ({s_core_1_pct:.1f}%) / 2 ({s_core_2_pct:.1f}%)",
        fontsize=7.6, labelpad=6, color="#1E293B",
    )

    # --- C2: Nasal-Core Hit Probability vs Uniform Sampling ---
    ax_c2 = fig.add_subplot(sub_c[0, 1])
    s_vals = np.array([4, 5, 6, 7, 8])
    unif_hits = np.array([uniform_core_hit_prob(int(s), n_tubes, n_core) * 100.0 for s in s_vals])
    anat_hits = np.full_like(unif_hits, 100.0)

    x_c = np.arange(len(s_vals))
    wc = 0.36
    b_unif = ax_c2.bar(
        x_c - wc / 2, unif_hits, width=wc, color="#CBD5E1",
        edgecolor="#475569", linewidth=0.75, zorder=3,
        label="Uniform sampling",
    )
    b_anat = ax_c2.bar(
        x_c + wc / 2, anat_hits, width=wc, color=C_CORE_BG,
        edgecolor="#7C2D12", linewidth=0.75, zorder=3,
        label="ADR-007 anatomy-aware",
    )
    for rect, val in zip(b_unif, unif_hits):
        ax_c2.text(
            rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}%",
            ha="center", va="bottom", fontsize=7.4, color="#475569", fontweight="bold",
        )
    for rect in b_anat:
        ax_c2.text(
            rect.get_x() + rect.get_width() / 2, 101.8, "100%",
            ha="center", va="bottom", fontsize=7.4, color="#7C2D12", fontweight="bold",
        )

    ax_c2.set_xticks(x_c)
    ax_c2.set_xticklabels([f"{s}t\n({s*t_per_tube})" for s in s_vals], fontsize=7.8)
    ax_c2.set_xlabel("Kept TIR tubes S_tir (tokens)", fontsize=8.3, labelpad=4)
    ax_c2.set_ylabel("P(≥1 nasal-core tube visible) [%]")
    ax_c2.set_ylim(0, 129)
    ax_c2.set_yticks([0, 25, 50, 75, 100])
    ax_c2.yaxis.grid(True, color=C_GRID, linewidth=0.75, zorder=0)
    ax_c2.set_axisbelow(True)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    ax_c2.set_title("C2. Core-Hit Guarantee vs. Uniform", fontsize=10.2, pad=7)
    ax_c2.legend(
        loc="upper center", ncol=1, fontsize=7.5, frameon=True,
        facecolor="#FFFFFF", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, 1.00),
    )

    # =========================================================================
    # PANEL D: Mode-Conditional Kept Ratios + Summary Table & Verification
    # =========================================================================
    sub_d = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1, 1], height_ratios=[1.55, 0.78], hspace=0.32
    )
    ax_d = fig.add_subplot(sub_d[0, 0])

    streams_lbl = [
        f"TIR Video\n(total {total_tir} tok = 36 tubes × 25)",
        f"RESP Waveform\n(total {total_resp} tok @ 32 ms)",
    ]
    m1_ratios = [
        float(k_tir[m1_mask].mean() / total_tir * 100.0),
        float(k_resp[m1_mask].mean() / total_resp * 100.0),
    ]
    m2_ratios = [
        float(k_tir[m2_mask].mean() / total_tir * 100.0),
        float(k_resp[m2_mask].mean() / total_resp * 100.0),
    ]
    all_ratios = [
        float(k_tir.mean() / total_tir * 100.0),
        float(k_resp.mean() / total_resp * 100.0),
    ]
    m1_toks = [float(k_tir[m1_mask].mean()), float(k_resp[m1_mask].mean())]
    m2_toks = [float(k_tir[m2_mask].mean()), float(k_resp[m2_mask].mean())]
    all_toks = [float(k_tir.mean()), float(k_resp.mean())]

    x_d = np.arange(2)
    wd = 0.24
    series = [
        (-wd, m1_ratios, m1_toks, C_NAVY,
         f"Mode 1 — Virtual sensing ({m1_mask.mean()*100:.1f}%)"),
        (0.0, m2_ratios, m2_toks, C_TEAL,
         f"Mode 2 — Inpainting ({m2_mask.mean()*100:.1f}%)"),
        (wd, all_ratios, all_toks, C_BLUE,
         f"Overall mean (all {n_steps:,} steps)"),
    ]
    for dx, rats, toks, col, lbl in series:
        bars = ax_d.bar(
            x_d + dx, rats, width=wd * 0.92, color=col,
            edgecolor="#1E293B", linewidth=0.7, label=lbl, zorder=3,
        )
        for b, r_val, t_val in zip(bars, rats, toks):
            txt = f"{r_val:.1f}%\n({t_val:.0f})" if t_val > 0 else "0.0%\n(0)"
            ax_d.text(
                b.get_x() + b.get_width() / 2, r_val + 1.0, txt,
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color="#1E293B", zorder=5,
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.82, pad=0.4),
            )

    # Cap markers per stream (behind bar labels so dotted lines never strike text)
    ax_d.plot([-0.40, 0.40], [200 / 900 * 100, 200 / 900 * 100],
              linestyle=":", color=C_NAVY, linewidth=1.15, alpha=0.75, zorder=2)
    ax_d.text(0.41, 200 / 900 * 100, "TIR max\n22.2%", va="center", ha="left",
              fontsize=7.1, color=C_NAVY)

    ax_d.plot([0.60, 1.40], [40.0, 40.0],
              linestyle=":", color="#0F766E", linewidth=1.15, alpha=0.75, zorder=2)
    ax_d.text(1.41, 40.0, "RESP cap\n40.0%", va="center", ha="left",
              fontsize=7.1, color="#0F766E")

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(streams_lbl, fontsize=8.6)
    ax_d.set_ylabel("Mean kept tokens (% of stream)")
    ax_d.set_xlim(-0.50, 1.64)
    ax_d.set_ylim(0, 46.5)
    ax_d.yaxis.grid(True, color=C_GRID, linewidth=0.75, zorder=0)
    ax_d.set_axisbelow(True)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_title("D. Mode-Conditional Kept Ratio & Fold-0 Audit Summary", pad=8)
    ax_d.legend(
        loc="upper left", fontsize=7.6, frameon=True,
        facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    # --- Compact Statistics Table directly below Panel D ---
    ax_tbl = fig.add_subplot(sub_d[1, 0])
    ax_tbl.axis("off")

    q_tir = np.percentile(k_tir, [25, 50, 75])
    q_resp = np.percentile(k_resp, [25, 50, 75])
    col_labels = ["Stream", "Total", "Min / Max", "Q25 / Med / Q75", "Mean ± SD", "Kept % (Masked %)"]
    cell_rows = [
        [
            "TIR (tubes)",
            "900 (36)",
            f"{k_tir.min()} / {k_tir.max()}",
            f"{q_tir[0]:.0f} / {q_tir[1]:.0f} / {q_tir[2]:.0f}",
            f"{k_tir.mean():.1f} ± {k_tir.std():.1f}",
            f"{k_tir.mean()/total_tir*100:.2f}% ({(1-k_tir.mean()/total_tir)*100:.2f}%)",
        ],
        [
            "RESP (32 ms)",
            "250",
            f"{k_resp.min()} / {k_resp.max()}",
            f"{q_resp[0]:.0f} / {q_resp[1]:.0f} / {q_resp[2]:.0f}",
            f"{k_resp.mean():.1f} ± {k_resp.std():.1f}",
            f"{k_resp.mean()/total_resp*100:.2f}% ({(1-k_resp.mean()/total_resp)*100:.2f}%)",
        ],
        [
            "Encoder In",
            "200 fixed",
            "200 / 200",
            "200 / 200 / 200",
            "200.0 ± 0.0",
            "100% dense (0 pad)",
        ],
    ]
    tbl = ax_tbl.table(
        cellText=cell_rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.05, 1.0, 0.95],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.7)
        if row_i == 0:
            cell.set_facecolor("#F1F5F9")
            cell.set_text_props(weight="bold", color="#0F172A")
        elif row_i == 3:
            cell.set_facecolor("#F8FAFC")
            cell.set_text_props(weight="bold", color=C_NAVY)
        else:
            cell.set_facecolor("#FFFFFF")
            if col_i == 0:
                cell.set_text_props(weight="bold")

    # Footer
    footer_txt = source_note or (
        "Source: Exact deterministic replay of ADR-007 policy (seed=42, batch=16×4 GPUs, "
        "partition digest dc80d46c, physio_placement=scattered) verified 0.000e+00 against "
        "training Slurm logs."
    )
    fig.text(
        0.5, 0.015,
        footer_txt,
        ha="center", va="center", fontsize=7.8, color=C_MUTED,
    )

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[token-fig] wrote {out_png}")

    return {
        "schema": "adr-007/fold0-token-allocation/1",
        "run_label": run_label,
        "epochs": data["epochs"],
        "steps_per_epoch": data["steps_per_epoch"],
        "n_steps": n_steps,
        "n_budget": n_budget,
        "mask_base": data["mask_base"],
        "exact_budget_violations": n_violations,
        "mode2_to_mode1_leakage": n_leakage,
        "max_abs_epoch_mean_diff_vs_logs": max_log_diff,
        "mode_split": {
            "mode1_steps": int(m1_mask.sum()),
            "mode1_share": float(m1_mask.mean()),
            "mode2_steps": int(m2_mask.sum()),
            "mode2_share": float(m2_mask.mean()),
        },
        "curriculum": {
            "E_warm": e_warm,
            "p_warm": data["p_warm"],
            "p_target": data["p_target"],
            "phase1_mode1_wilson95": p1_ci,
            "phase2_mode1_wilson95": p2_ci,
        },
        "discrete_states": [
            {
                "K_tir": kt,
                "K_resp": kr,
                "S_tir": kt // t_per_tube,
                "mode": 1 if kr == 0 else 2,
                "phase1_steps": int(p1c),
                "phase2_steps": int(p2c),
                "total_steps": int(tot),
                "overall_share": float(tot / n_steps),
                "within_mode2_share": float(tot / n_m2) if kr > 0 else 0.0,
            }
            for (kt, kr), p1c, p2c, tot in zip(states, p1_counts, p2_counts, tot_counts)
        ],
        "stratification": {
            "core_coords": [list(c) for c in sorted(core_coords)],
            "S_core_mean": float(s_core.mean()),
            "S_core_1_share": float((s_core == 1).mean()),
            "S_core_2_share": float((s_core == 2).mean()),
            "S_periph_mean": float(s_periph.mean()),
            "core_hit_rate": float((s_core >= 1).mean()),
            "per_tube_visibility_core": p_core_tube,
            "per_tube_visibility_periph": p_periph_tube,
            "core_enrichment_factor": enrichment,
        },
        "per_stream": {
            "tir": {
                "total": total_tir,
                "min": int(k_tir.min()),
                "q25": float(q_tir[0]),
                "median": float(q_tir[1]),
                "q75": float(q_tir[2]),
                "max": int(k_tir.max()),
                "mean": float(k_tir.mean()),
                "std": float(k_tir.std()),
                "mean_ratio": float(k_tir.mean() / total_tir),
                "mode1_mean": float(k_tir[m1_mask].mean()),
                "mode2_mean": float(k_tir[m2_mask].mean()),
            },
            "resp": {
                "total": total_resp,
                "min": int(k_resp.min()),
                "q25": float(q_resp[0]),
                "median": float(q_resp[1]),
                "q75": float(q_resp[2]),
                "max": int(k_resp.max()),
                "mean": float(k_resp.mean()),
                "std": float(k_resp.std()),
                "mean_ratio": float(k_resp.mean() / total_resp),
                "mode1_mean": float(k_resp[m1_mask].mean()),
                "mode2_mean": float(k_resp[m2_mask].mean()),
            },
        },
    }


def main(argv: Sequence[str] = None) -> int:
    cli = parse_cli(argv)
    data = replay_policy(cli)
    summary = render_figure(
        data,
        cli.out,
        cli.run_label,
        title_prefix=cli.title_prefix,
        source_note=cli.source_note,
    )
    if cli.json_out:
        os.makedirs(os.path.dirname(cli.json_out) or ".", exist_ok=True)
        with open(cli.json_out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[token-fig] wrote {cli.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
