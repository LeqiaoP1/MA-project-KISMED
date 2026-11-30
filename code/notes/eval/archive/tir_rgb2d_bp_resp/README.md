# `tir_rgb2d_bp_resp` — Four-Stream Stage-2 Pre-Training Records *(Archived — Out of Scope)*

> **Status: Archived (2026-11-30) — Out of Scope (four-stream pre-training retired).**
> Four-stream Stage-2 pre-training (`tir,rgb2d,bp,resp`, ViT-Small random init, `EXP-20261121-01`)
> is no longer in scope for this study. These Fold-0 records are preserved read-only for provenance
> (including the zero-shot Mode-1 collapse evidence cited by [`ADR-008`](../../../design/ADR-008-composite-objective-and-cross-modal-alignment.md)).
> - **Archived run protocol:** [`code/notes/plan/experiments/archive/exp_20261121_fourstream_vits_random.md`](../../../plan/experiments/archive/exp_20261121_fourstream_vits_random.md)
> - **Archived config:** `code/configs/pretrain/archive/stage2_fourstream_tir_rgb2d_bp_resp_small_random.yaml`
> - **Active baseline track:** [`code/notes/eval/baselines/tir_resp/README.md`](../../baselines/tir_resp/README.md) (`tir,resp` under `ADR-007` / `ADR-008` / `ADR-017`)

## Archived Artefacts (Fold 0)

| File | Scope |
| :--- | :--- |
| [`cache_preflight.md`](cache_preflight.md) | Offline cache parity & BP window yield preflight |
| [`full_dataset_preflight.md`](full_dataset_preflight.md) | 5-fold clip counts & T4 peak VRAM preflight |
| [`stage2_smoke.md`](stage2_smoke.md) | Local Fold-0 dev smoke (G1–G5) |
| [`hpc_throughput.md`](hpc_throughput.md) | Lichtenberg 4×A100 throughput & `acc_short` chain sizing |
| [`fold0_pretrain_150ep.md`](fold0_pretrain_150ep.md) | Completed 150-epoch Fold-0 Stage-2 run record |
| [`kept_ratio_distribution.md`](kept_ratio_distribution.md) | Constant-budget kept-ratio histograms (`kept_ratio_by_mode.png`, `kept_ratio_hist.png`) |
| [`multimae_style_panel.md`](multimae_style_panel.md) | MultiMAE Figure-6-style qualitative panel (`multimae_style_kept_density.png`) |
| [`resp_recon_arms_ab.md`](resp_recon_arms_ab.md) | Frozen Mode-1 zero-shot collapse diagnosis (`r_masked = +0.0062`, `mse = 1.0254 z²`) |
