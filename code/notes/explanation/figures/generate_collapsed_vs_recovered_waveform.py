#!/usr/bin/env python3
"""Visual comparison of collapsed/damped Pure-MSE vs. non-collapsed ADR-008
virtual-sensing (K_resp = 0, TIR-900 deterministic) RESP waveforms on two
held-out Fold-0 test subjects (both 2-stream models).

Runs CPU-only inference (zero GPU required, safe on login nodes).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

OUT_PATH = Path(__file__).resolve().parent / "stage2_collapsed_vs_recovered_waveforms_fold0.png"

ARMS = [
    (
        "Pure MSE (ADR-007)\nCollapsed — RESP (z)",
        "Pure MSE (2-stream ADR-007: λ_resp=0.5, α/β/γ=1/0/0, λ_align=0)",
        "/work/scratch/ne95ocyg/exp_20261128_adr007_tir_resp_pure_mse/fold0/stage2/checkpoints/checkpoint-0149.pth",
        "#C84B31",  # coral red (collapsed)
    ),
    (
        "Full ADR-008\nRecovered — RESP (z)",
        "Full ADR-008 (2-stream: λ_resp=5.0, α/β/γ=1/2/1, λ_align=0.5)",
        "/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth",
        "#0D9488",  # teal (recovered)
    ),
]

CLIPS = [
    ("M042", "M042_T7", 48.0, "Unseen Test Subject M042 (M042_T7, t = 48–56 s)"),
    ("F053", "F053_T6", 56.0, "Unseen Test Subject F053 (F053_T6, t = 56–64 s)"),
]


def main():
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

    wanted = {(s, sess, round(t, 6)) for s, sess, t, _ in CLIPS}
    found = {}
    for i in idx:
        e = ds.entries[i]
        k = (str(e.get("subject")), str(e.get("session")), round(float(e.get("t_start", -1)), 6))
        if k in wanted:
            found[k] = i
    if len(found) != len(CLIPS):
        raise SystemExit(f"Missing clips: wanted={wanted}, found={set(found)}")

    dev = torch.device("cpu")
    items = {k: ds[i] for k, i in found.items()}

    results = []
    fs = 1000.0
    for arm_short, arm_full, ckpt_path, color in ARMS:
        ck = load_checkpoint(ckpt_path)
        model = build_model(ck, dev)
        model.eval()
        fs = float(model.fs)
        pa = SimpleNamespace(
            kept_tir=1.0, kept_resp=0.0, resp_probe="hidden",
            exempt_budget=True, kept_rgb2d=-1.0, kept_resp_tokens=-1,
            kept_bp=-1.0, resp_span_start=-1, resp_span_end=-1,
            ablate_stream="", ablate_mode="zero",
        )
        plan, _ = pin_masking(model, pa)
        arm_res = {}
        for s, sess, t0, _ in CLIPS:
            key = (s, sess, round(t0, 6))
            it = items[key]
            batch = {k: it[k].unsqueeze(0).to(dev).float() for k in it}
            gen = torch.Generator().manual_seed(0)
            with torch.inference_mode():
                out = model(batch, plan=plan, placement_generator=gen)
            pred = out["preds"]["resp"].detach().float().cpu().numpy().reshape(-1)
            true = batch["resp"].detach().float().cpu().numpy().reshape(-1)
            arm_res[key] = {
                "pred": pred,
                "true": true,
                "r": float(np.corrcoef(pred, true)[0, 1]),
                "mse": float(np.mean((pred - true) ** 2)),
                "var_hat": float(np.var(pred)),
                "pred_bpm": 60.0 * _band_peak_hz(pred, fs, 0.10, 0.60),
                "true_bpm": 60.0 * _band_peak_hz(true, fs, 0.10, 0.60),
            }
        results.append((arm_short, arm_full, color, arm_res))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "savefig.dpi": 220,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 6.4), sharex=True, sharey=True)
    fig.suptitle(
        "2-Stream Virtual Sensing (K_resp = 0, TIR-900): Collapsed Pure-MSE vs. Non-Collapsed ADR-008 Waveforms",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    first_key = (CLIPS[0][0], CLIPS[0][1], round(CLIPS[0][2], 6))
    t_axis = np.arange(len(results[0][3][first_key]["true"])) / fs

    for row_idx, (arm_short, arm_full, color, arm_res) in enumerate(results):
        for col_idx, (s, sess, t0, col_title) in enumerate(CLIPS):
            ax = axes[row_idx, col_idx]
            key = (s, sess, round(t0, 6))
            res = arm_res[key]

            ax.axhline(0.0, color="#CBD5E1", lw=0.9, ls=":", zorder=1)
            # Subtle collapse band around 0 in top row to emphasize flat damping
            if row_idx == 0:
                ax.axhspan(-0.5, 0.5, color="#FEE2E2", alpha=0.35, zorder=0)
            ax.plot(t_axis, res["true"], color="#334155", lw=1.55, ls="--", alpha=0.88, zorder=3)
            ax.plot(t_axis, res["pred"], color=color, lw=2.2, zorder=4)

            badge = (
                f"Var(ŷ) = {res['var_hat']:.2f}   |   r = {res['r']:+.2f}   |   "
                f"MSE = {res['mse']:.2f}   |   Rate = {res['pred_bpm']:.1f} / {res['true_bpm']:.1f} bpm"
            )
            ax.text(
                0.015, 0.94, badge, transform=ax.transAxes,
                ha="left", va="top", fontsize=8.4, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=color, alpha=0.95, lw=1.1),
                zorder=6,
            )

            ax.set_xlim(0.0, 8.0)
            ax.set_ylim(-2.5, 3.1)
            ax.grid(True, color="#F1F5F9", lw=0.7, zorder=0)

            if row_idx == 0:
                ax.set_title(col_title, fontsize=10.2, fontweight="bold", pad=10, color="#0F172A")
            if col_idx == 0:
                ax.set_ylabel(arm_short, fontsize=9.1, fontweight="bold", color=color)
            if row_idx == 1:
                ax.set_xlabel("Time within clip (s)", fontsize=9.5)

    legend_handles = [
        Line2D([0], [0], color="#334155", lw=1.6, ls="--", label="Ground-truth RESP (contact belt, hidden from model)"),
        Line2D([0], [0], color=ARMS[0][3], lw=2.2, label=ARMS[0][1]),
        Line2D([0], [0], color=ARMS[1][3], lw=2.2, label=ARMS[1][1]),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=2, fontsize=8.2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        columnspacing=1.8, handlelength=2.2,
    )

    fig.tight_layout(rect=[0.01, 0.04, 0.99, 0.835])
    fig.text(
        0.5, 0.010,
        "Illustrative Fold-0 test clips from the lower tail of 2-stream Pure-MSE variance (TIR-900, K_resp = 0, deterministic, epoch 149). "
        "Across all 27 test subjects (1,742 clips):\n"
        "Pure MSE median Var(ŷ) = 0.403, r = +0.289 (mean MSE = 1.044) vs. ADR-008 median Var(ŷ) = 0.652 (+62%, 27/27 subjects higher), r = +0.382 (paired Δ = +0.090, t = +12.7).",
        ha="center", fontsize=7.4, color="#64748B",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    plt.close(fig)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
