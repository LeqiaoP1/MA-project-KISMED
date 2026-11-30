#!/usr/bin/env python3
"""Visualize Mode-1 ("virtual sensing", K_resp = 0) reconstructed RESP waveforms
across three Fold-0 Stage-2 arms on one held-out test subject:

  - P0: ADR-007 Pure MSE               (lambda_resp = 0.5, alpha/beta/gamma = 1/0/0, lambda_align = 0.0)
  - I0: ADR-008 Composite only         (lambda_resp = 5.0, alpha/beta/gamma = 1/2/1, lambda_align = 0.0)
  - A0: Full ADR-008 (+ InfoNCE)       (lambda_resp = 5.0, alpha/beta/gamma = 1/2/1, lambda_align = 0.5)

Runs CPU-only single-clip inference (zero GPU required, safe on login nodes).
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from runners.run_eval_recon import (  # noqa: E402
    _band_peak_hz,
    _held_out_subjects,
    build_eval_dataset,
    build_model,
    load_checkpoint,
    pin_masking,
)

OUT_DIR = Path(__file__).resolve().parent

ARMS = [
    (
        "P0: Pure MSE",
        "P0: Pure MSE (ADR-007: λ_resp=0.5, α/β/γ=1/0/0, λ_align=0)",
        "/work/scratch/ne95ocyg/exp_20261128_adr007_tir_resp_pure_mse/fold0/stage2/checkpoints/checkpoint-0149.pth",
        "#64748B",  # slate
    ),
    (
        "I0: No InfoNCE",
        "I0: Composite only (λ_resp=5.0, α/β/γ=1/2/1, λ_align=0)",
        "/work/scratch/ne95ocyg/exp_20261129_adr008_no_infonce/fold0/stage2/checkpoints/checkpoint-0149.pth",
        "#D97706",  # amber
    ),
    (
        "A0: Full ADR-008",
        "A0: Full ADR-008 (+ InfoNCE: λ_resp=5.0, α/β/γ=1/2/1, λ_align=0.5)",
        "/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth",
        "#0D9488",  # teal
    ),
]

MODES = [
    ("TIR-200", "Mode-1 Virtual Sensing: TIR-200 (200 TIR / 0 RESP tokens)", False),
    ("TIR-900", "Full-Frame Virtual Sensing: TIR-900 (900 TIR / 0 RESP tokens)", True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="F034")
    ap.add_argument("--session", default="F034_T7")
    ap.add_argument("--t_start", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_DIR / "stage2_virtual_sensing_waveforms_fold0.png"))
    args = ap.parse_args()

    # Load dataset once using A0's exact pinned Fold-0 test partition
    ckpt_ref = load_checkpoint(ARMS[-1][2])
    cargs = ckpt_ref["args"]
    part_path = "/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/partition.json"
    held, _, _ = _held_out_subjects(cargs, part_path)
    dummy_a = SimpleNamespace(
        split="test", subjects="", tasks="", max_clips=0, preload=False,
        roi_cache=getattr(cargs, "roi_cache", ""),
        resp_cache=getattr(cargs, "resp_cache", ""),
        raw_root=getattr(cargs, "raw_root", ""),
        data_checkpoint="",
    )
    ds, idx = build_eval_dataset(cargs, dummy_a, held)

    target_key = (args.subject, args.session, round(float(args.t_start), 6))
    clip_idx = None
    for i in idx:
        e = ds.entries[i]
        k = (str(e.get("subject")), str(e.get("session")), round(float(e.get("t_start", -1)), 6))
        if k == target_key:
            clip_idx = i
            break
    if clip_idx is None:
        raise SystemExit(f"Target clip {target_key} not found in Fold-0 test set")

    item = ds[clip_idx]
    dev = torch.device("cpu")
    batch = {k: item[k].unsqueeze(0).to(dev).float() for k in item}

    results = []  # list of (arm_short, arm_full, color, {mode_key: dict})
    fs = 1000.0
    for arm_short, arm_full, ckpt_path, color in ARMS:
        ck = load_checkpoint(ckpt_path)
        model = build_model(ck, dev)
        model.eval()
        fs = float(model.fs)
        arm_res = {}
        for mode_key, _, exempt_budget in MODES:
            pa = SimpleNamespace(
                kept_tir=1.0, kept_resp=0.0, resp_probe="hidden",
                exempt_budget=exempt_budget, kept_rgb2d=-1.0, kept_resp_tokens=-1,
                kept_bp=-1.0, resp_span_start=-1, resp_span_end=-1,
                ablate_stream="", ablate_mode="zero",
            )
            plan, _ = pin_masking(model, pa)
            gen = torch.Generator().manual_seed(int(args.seed))
            with torch.inference_mode():
                out = model(batch, plan=plan, placement_generator=gen)
            pred = out["preds"]["resp"].detach().float().cpu().numpy().reshape(-1)
            true = batch["resp"].detach().float().cpu().numpy().reshape(-1)
            r = float(np.corrcoef(pred, true)[0, 1])
            mse = float(np.mean((pred - true) ** 2))
            var_hat = float(np.var(pred))
            pred_bpm = 60.0 * _band_peak_hz(pred, fs, 0.10, 0.60)
            true_bpm = 60.0 * _band_peak_hz(true, fs, 0.10, 0.60)
            arm_res[mode_key] = {
                "pred": pred, "true": true, "r": r, "mse": mse,
                "var_hat": var_hat, "pred_bpm": pred_bpm, "true_bpm": true_bpm,
            }
        results.append((arm_short, arm_full, color, arm_res))

    # --- Plot: 3 stacked rows (arms) x 2 columns (TIR-200 vs TIR-900) ---
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "savefig.dpi": 220,
    })

    fig, axes = plt.subplots(3, 2, figsize=(13.6, 8.0), sharex=True, sharey=True)
    fig.suptitle(
        f"Virtual Sensing (K_resp = 0): Reconstructed RESP Waveform Across Stage-2 Arms\n"
        f"Unseen Fold-0 Test Subject {args.subject} — Session {args.session} (t = {args.t_start:.0f}–{args.t_start + 8.0:.0f} s, 8 s clip)",
        fontsize=12.0, fontweight="bold", y=0.978,
    )

    t_axis = np.arange(len(results[0][3]["TIR-200"]["true"])) / fs

    # Symmetric y-range with clean room for badge at top
    y_true = results[0][3]["TIR-200"]["true"]
    y_lim = max(2.6, float(np.max(np.abs(y_true))) + 0.85)

    for row_idx, (arm_short, arm_full, color, arm_res) in enumerate(results):
        for col_idx, (mode_key, mode_title, _) in enumerate(MODES):
            ax = axes[row_idx, col_idx]
            res = arm_res[mode_key]
            ax.axhline(0.0, color="#E2E8F0", lw=0.8, zorder=1)
            ax.plot(
                t_axis, res["true"], color="#334155", lw=1.45, ls="--", alpha=0.85, zorder=3,
            )
            ax.plot(
                t_axis, res["pred"], color=color, lw=2.0, zorder=4,
            )

            badge = (
                f"r = {res['r']:+.2f}   |   MSE = {res['mse']:.2f}   |   "
                f"Var(ŷ) = {res['var_hat']:.2f}   |   Rate = {res['pred_bpm']:.1f} / {res['true_bpm']:.1f} bpm"
            )
            ax.text(
                0.015, 0.94, badge, transform=ax.transAxes,
                ha="left", va="top", fontsize=8.3, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=color, alpha=0.94, lw=1.0),
                zorder=6,
            )

            ax.set_xlim(0.0, 8.0)
            ax.set_ylim(-y_lim * 0.92, y_lim * 1.14)
            ax.grid(True, color="#F1F5F9", lw=0.7, zorder=0)

            if row_idx == 0:
                ax.set_title(mode_title, fontsize=10.3, fontweight="bold", pad=10, color="#0F172A")
            if col_idx == 0:
                ax.set_ylabel(f"{arm_short}\nRESP (z)", fontsize=9.2, fontweight="bold", color=color)
            if row_idx == 2:
                ax.set_xlabel("Time within clip (s)", fontsize=9.5)

    # Shared compact 2x2 legend under suptitle with exact arm hyperparams
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="#334155", lw=1.6, ls="--", label="Ground-truth RESP (contact belt, hidden from model)"),
        Line2D([0], [0], color=ARMS[0][3], lw=2.2, label=ARMS[0][1]),
        Line2D([0], [0], color=ARMS[1][3], lw=2.2, label=ARMS[1][1]),
        Line2D([0], [0], color=ARMS[2][3], lw=2.2, label=ARMS[2][1]),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.916),
        ncol=2, fontsize=8.2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        columnspacing=1.8, handlelength=2.2,
    )

    fig.tight_layout(rect=[0.01, 0.03, 0.99, 0.845])
    fig.text(
        0.5, 0.008,
        f"Zero-shot Stage-2 pretext reconstruction (epoch 149, Fold-0 held-out test subject {args.subject}, identical clip & seed={args.seed} mask draw across arms). "
        "Left: budget-matched 8/36 TIR tubes (200 tokens); Right: full 36/36 TIR tubes (900 tokens, deterministic).",
        ha="center", fontsize=7.6, color="#64748B",
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
