#!/usr/bin/env python3
"""Compare Mode-1 virtual-sensing (K_resp = 0) reconstructed RESP waveforms between:
  - Earlier 3-stream Pure MSE (ADR-005: tir=225 + rgb2d=125 = 350 visual tokens, K_resp=0)
  - Latest 2-stream ADR-008   (ADR-007+008: tir=200 visual tokens, K_resp=0)

Evaluates both frozen Stage-2 Fold-0 checkpoints (epoch 149) on identical 8-second
clips from two unseen Fold-0 test subjects (CPU-only, zero GPU required).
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

OUT_PATH = Path(__file__).resolve().parent / "stage2_3stream_vs_adr008_waveforms_fold0.png"

CKPT_3STREAM = "/work/scratch/ne95ocyg/pretrain/adr005_3stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth"
PART_3STREAM = "/work/scratch/ne95ocyg/pretrain/adr005_3stream_fold0/fold0/partition.json"

CKPT_2STREAM = "/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth"
PART_2STREAM = "/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/partition.json"

CLIPS = [
    ("F005", "F005_T3", 56.0, "Unseen Test Subject F005 (F005_T3, t = 56–64 s)"),
    ("F063", "F063_T3", 16.0, "Unseen Test Subject F063 (F063_T3, t = 16–24 s)"),
]


def run_arm(ckpt_path, part_path, mask_kwargs, clips):
    dev = torch.device("cpu")
    ck = load_checkpoint(ckpt_path)
    cargs = ck["args"]
    model = build_model(ck, dev)
    model.eval()
    fs = float(model.fs)

    pa = SimpleNamespace(
        kept_tir=mask_kwargs.get("kept_tir", 1.0),
        kept_rgb2d=mask_kwargs.get("kept_rgb2d", -1.0),
        kept_resp=0.0,
        kept_resp_tokens=-1,
        kept_bp=-1.0,
        resp_probe="hidden",
        exempt_budget=mask_kwargs.get("exempt_budget", False),
        resp_span_start=-1,
        resp_span_end=-1,
        ablate_stream="",
        ablate_mode="zero",
    )
    plan, caption = pin_masking(model, pa)
    print(f"[arm] {ckpt_path}\n      {caption}")

    held, _, _ = _held_out_subjects(cargs, part_path)
    dummy_a = SimpleNamespace(
        split="test", subjects="", tasks="", max_clips=0, preload=False,
        roi_cache=getattr(cargs, "roi_cache", ""),
        rgb2d_cache=getattr(cargs, "rgb2d_cache", ""),
        resp_cache=getattr(cargs, "resp_cache", ""),
        raw_root=getattr(cargs, "raw_root", ""),
        data_checkpoint="",
    )
    ds, idx = build_eval_dataset(cargs, dummy_a, held)

    wanted = {(s, sess, round(t0, 6)) for s, sess, t0, _ in clips}
    found = {}
    for i in idx:
        e = ds.entries[i]
        k = (str(e.get("subject")), str(e.get("session")), round(float(e.get("t_start", -1)), 6))
        if k in wanted:
            found[k] = i
    if len(found) != len(clips):
        raise SystemExit(f"Missing clips for {ckpt_path}: wanted={wanted}, found={set(found)}")

    out_map = {}
    for s, sess, t0, _ in clips:
        key = (s, sess, round(t0, 6))
        it = ds[found[key]]
        batch = {k: it[k].unsqueeze(0).to(dev).float() for k in it}
        gen = torch.Generator().manual_seed(0)
        with torch.inference_mode():
            out = model(batch, plan=plan, placement_generator=gen)
        pred = out["preds"]["resp"].detach().float().cpu().numpy().reshape(-1)
        true = batch["resp"].detach().float().cpu().numpy().reshape(-1)
        r = float(np.corrcoef(pred, true)[0, 1]) if pred.std() > 1e-8 else 0.0
        mse = float(np.mean((pred - true) ** 2))
        var_hat = float(np.var(pred))
        pred_bpm = 60.0 * _band_peak_hz(pred, fs, 0.10, 0.60)
        true_bpm = 60.0 * _band_peak_hz(true, fs, 0.10, 0.60)
        print(f"      {sess}@{t0:.0f}s | Var={var_hat:.3f} r={r:+.3f} MSE={mse:.3f} rate={pred_bpm:.1f}/{true_bpm:.1f} bpm")
        out_map[key] = {
            "pred": pred, "true": true, "r": r, "mse": mse,
            "var_hat": var_hat, "pred_bpm": pred_bpm, "true_bpm": true_bpm,
        }
    return out_map, fs


def main():
    res_3s, fs = run_arm(
        CKPT_3STREAM, PART_3STREAM,
        dict(kept_tir=0.25, kept_rgb2d=0.139, exempt_budget=False),
        CLIPS,
    )
    res_2s, _ = run_arm(
        CKPT_2STREAM, PART_2STREAM,
        dict(kept_tir=1.0, kept_rgb2d=-1.0, exempt_budget=False),
        CLIPS,
    )

    rows = [
        (
            "3-Stream Pure MSE\n(Collapsed — RESP z)",
            "Earlier 3-Stream Pure MSE (tir=225 + rgb2d=125 = 350 visual tokens, K_resp=0)",
            "#C84B31",
            res_3s,
        ),
        (
            "2-Stream ADR-008\n(Recovered — RESP z)",
            "Latest 2-Stream ADR-008 (tir=200 visual tokens, Composite + InfoNCE, K_resp=0)",
            "#0D9488",
            res_2s,
        ),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "savefig.dpi": 220,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 6.4), sharex=True, sharey=True)
    fig.suptitle(
        "Virtual Sensing (Mode 1, K_resp = 0): Earlier 3-Stream Pure MSE vs. Latest 2-Stream ADR-008",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    first_key = (CLIPS[0][0], CLIPS[0][1], round(CLIPS[0][2], 6))
    t_axis = np.arange(len(res_2s[first_key]["true"])) / fs

    for row_idx, (row_ylabel, _, color, arm_res) in enumerate(rows):
        for col_idx, (s, sess, t0, col_title) in enumerate(CLIPS):
            ax = axes[row_idx, col_idx]
            key = (s, sess, round(t0, 6))
            res = arm_res[key]

            ax.axhline(0.0, color="#CBD5E1", lw=0.9, ls=":", zorder=1)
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
            ax.set_ylim(-2.6, 3.2)
            ax.grid(True, color="#F1F5F9", lw=0.7, zorder=0)

            if row_idx == 0:
                ax.set_title(col_title, fontsize=10.2, fontweight="bold", pad=10, color="#0F172A")
            if col_idx == 0:
                ax.set_ylabel(row_ylabel, fontsize=9.1, fontweight="bold", color=color)
            if row_idx == 1:
                ax.set_xlabel("Time within clip (s)", fontsize=9.5)

    legend_handles = [
        Line2D([0], [0], color="#334155", lw=1.6, ls="--", label="Ground-truth RESP (contact belt, hidden from model)"),
        Line2D([0], [0], color=rows[0][2], lw=2.2, label=rows[0][1]),
        Line2D([0], [0], color=rows[1][2], lw=2.2, label=rows[1][1]),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=1, fontsize=8.3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        handlelength=2.4,
    )

    fig.tight_layout(rect=[0.01, 0.045, 0.99, 0.805])
    fig.text(
        0.5, 0.010,
        "End-to-end evolution on identical Fold-0 held-out test clips (epoch 149, K_resp = 0, seed = 0): 3-stream Pure MSE uses 350 visual tokens (225 TIR + 125 RGB2D) vs. 2-stream ADR-008\n"
        "using only 200 TIR tokens. Across all 27 Fold-0 test subjects: 3-stream r = +0.113 (MSE 1.041) → 2-stream ADR-007 Pure MSE r = +0.227 → 2-stream ADR-008 r = +0.326 (TIR-200) / +0.382 (TIR-900).",
        ha="center", fontsize=7.3, color="#64748B",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    plt.close(fig)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
