# ADR-016 — Fold-0 A100 `bf16` Throughput, VRAM & RESP Reconstruction Parity (`EXP-20261202-01`)

**Folder:** `code/notes/eval/baselines/tir_resp/` (indexed in [`README.md`](README.md)).
**Protocol:** [`code/notes/plan/experiments/exp_20261202_adr016_bf16_adr017_parity.md`](../../../plan/experiments/exp_20261202_adr016_bf16_adr017_parity.md).
**Governing ADR:** [`code/notes/design/ADR-016-mixed-precision-and-ddp-accumulation.md`](../../../design/ADR-016-mixed-precision-and-ddp-accumulation.md) (Criterion 3 HPC GPU adoption gate).
**Status:** measured 2026-12-02 — **ALL GATES PASS (G0, G1a–G1c, G2a–G2c)**; promotes `ADR-016` to **`Accepted`** for `bf16` on Ampere+ GPUs.

---

## 1. What was evaluated

| Field | Value |
| :--- | :--- |
| **Target arm (`B1`)** | `configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml` verbatim + `--amp_dtype bf16` (`103,906,080` params; 2-stream `tir,resp`, ADR-008 composite loss + InfoNCE, ADR-017 `masked_span[63, 125]`) |
| **FP32 anchor (`M0`)** | Identical config with `--amp_dtype none` (`exp_20261127_adr017_tir_resp`, `checkpoint-0149.pth` sha256 `6c80aa4e4327…`) |
| **Checkpoint (`B1`)** | `/work/scratch/ne95ocyg/exp_20261202_adr016_bf16_adr017/fold0/stage2/checkpoints/checkpoint-0149.pth` (sha256 `3c35fa7e9a92…`) |
| **Partition** | Fold 0 (`split_seed=42`, `split_stratify=sex`, `digest = dc80d46cf8e7…` — identical to `M0` and `A0`) |
| **Hardware** | Lichtenberg `acc_short`, node **`gaoc0001`**, `4 × NVIDIA A100-SXM4-40GB`, `batch_size=16`/GPU (`64` global) for all four 2×2 cells |
| **Pre-training jobs** | `57928166` (`B1` pre-Fix A, ep `0..13`), `57932769` (`B1` + Fix A, ep `11..136`), `57936209` (`B1` + Fix A, ep `131..149`), `57945965` (`FP32` + Fix A 5-epoch matched throughput/VRAM bench) |
| **Fold-0 `val` probe jobs** | `57940069` (`respmax_masked_span`, `mid_masked_span`, `mode1`) and `57940127` (`remote_sensing`, `remote_sensing_tir_rolled`), `1 × A100`, FP32 inference, 14 `val` subjects / **1,194 clips** × 5 mask draws (`--seed 0 --batch_size 16 --preload --gap_min_tokens 63 --gap_max_tokens 125`) |
| **Raw JSON reports** | `output/eval/exp_20261202_adr016_bf16_adr017_fold0/val/val_N1/` (plus paired `b1_vs_m0_*` JSONs against `output/eval/exp_20261130_adr017_lowsigw_fold0/val/val_M0/`) |

Pre-run AMP fixes landed and verified before execution (**Gate G0**, `1,009/1,009` pytest passing):
1. Scoped `autocast_context` strictly to forward/loss (exiting before `backward()` / `loss_scaler(...)` / `optimizer.step()`) in `code/engines/pretrain.py` and `code/engines/au_probe.py`.
2. Guarded `symmetric_infonce` (`code/core/align_infonce.py`) and `MaskedPearsonLoss` / `BandLimitedSpectralLoss` / `CompositeRespLoss` (`code/core/resp_composite.py`) with `torch.autocast(device_type=..., enabled=False)` so cosine logits at `τ = 0.07`, Pearson reductions, and rFFT/PSD terms remain strictly FP32.
3. **Fix A (zero-rebuild loader optimization)** added between Link 1 (`57928166`) and Link 2 (`57932769`): zero-copy `np.memmap` slicing of uncompressed `.npz` TIR-ROI shards (`data/roi_cache.py`), strided-before-resize slicing (`data/tir_resp_dataset.py`), `resp_cache_lru=1024`, and `persistent_workers=(nw > 0)` + `num_workers` fix (`runners/_common.py`).

---

## 2. 2 × 2 Throughput & Peak VRAM Decomposition (`gaoc0001`, 4 × A100)

| Arm | Slurm Job (`gaoc0001`) | Steady-state `s/it` | Steady-state epoch time | Peak VRAM (alloc / res) | Speedup vs. FP32 baseline |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **FP32 (pre-Fix A)** | `57493846` / `57831624` | `0.6375 s/it` | `71.4 s/ep` (~20 ep / 25 min) | `6.78 GB / 11.03 GB` | `1.00×` *(anchor)* |
| **`bf16` (pre-Fix A)** | `57928166` | `0.8369 s/it` | `93.7 s/ep` *(I/O-bound)* | — | `0.76×` *(scratch contention)* |
| **FP32 + Fix A** | `57945965` | `0.2903 s/it` (`data 0.0001 s`) | **`32.5 s/ep`** (`0:00:32`) | **`6.79 GB / 9.15 GB`** | **`2.20×`** *(pure Fix A)* |
| **`bf16` + Fix A** | `57932769` / `57936209` | `0.0880 s/it` (`data 0.0001 s`) | **`9.8 s/ep`** (`0:00:09`, 126 ep / 25 min) | **`5.08 GB / 5.99 GB`** | **`7.29×`** *(combined)* |

- **Pure Fix A (I/O) speedup** (`FP32 pre-Fix A → FP32 + Fix A`): **`2.20×`** (`71.4 s → 32.5 s/ep`), reducing `data` wait to `0.0001 s`.
- **Pure `bf16` (A100 Tensor Core) speedup** (`FP32 + Fix A → bf16 + Fix A`): **`3.30×`** (`32.5 s → 9.8 s/ep`, `0.2903 → 0.0880 s/it`) and **−25.2% allocated / −34.5% reserved VRAM** (`6.79 → 5.08 GB` alloc, `9.15 → 5.99 GB` res).
- **Critical operational finding**: Without Fix A, `bf16` produced **zero wall-clock gain** (`93.7 s/ep`) because reading full 66–208 MB `.npz` shards per shuffled clip saturated `/work/scratch` I/O (~4.2 GB/step). Eliminating the read amplification unlocked the full `3.30×` `bf16` speedup (`7.29×` combined), cutting a 150-epoch Fold-0 run from **~6.5 hours (~15 links)** to **~25–30 minutes (1–2 links)**.

---

## 3. Convergence & Epoch-149 FP32 Validation Check (`metrics.jsonl`)

Zero NaN/Inf steps or AMP warnings across all 150 epochs (`57928166` + `57932769` + `57936209`).

| Checkpoint / Stage | Metric | `M0` (FP32) | `B1` (`bf16`) | Relative Delta |
| :--- | :--- | ---: | ---: | ---: |
| Epoch 0 (val) | `joint_loss` | `22.3147` | `22.3145` | `−0.001%` |
| Epoch 5 (val) | `joint_loss` | `17.8393` | `17.5432` | `−1.66%` |
| Epoch 10 (val) | `joint_loss` | `11.9932` | `12.4606` | `+3.90%` |
| Epoch 75 (val) | `joint_loss` | `9.60` | `9.6628` | `+0.65%` |
| **Epoch 149 (val)** | **`joint_loss`** | **`10.1550`** | **`10.2070`** | **`+0.51%`** |
| **Epoch 149 (val)** | **`mse_tir`** | **`0.8222`** | **`0.8242`** | **`+0.24%`** *(Gate G2c `±5%` PASS)* |
| **Epoch 149 (val)** | **`mse_resp`** | **`0.6226`** | **`0.6262`** | **`+0.58%`** |

Epoch-149 `[val] objective` decomposition for `B1`: `align_active=0.5719`, `loss_align=0.0091`, `resp_mse=0.6262`, `resp_pearson=0.3976`, `resp_spectral=0.4542`.

---

## 4. Paired Fold-0 `val` RESP Inpainting & Reconstruction Parity (`B1 − M0`)

Subject medians and paired clip-aligned `Δ(B1 − M0)` (per-clip delta → per-subject median → median and 95% bootstrap CI over 14 subjects, 2,000 resamples, seed 0; `1,194/1,194` matched clips):

| Condition | Metric | `M0` (FP32) | `B1` (`bf16`) | Paired `Δ (B1 − M0)` [95% CI] | Gate Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`respmax` 100/100** (`masked_span`) | `r_masked` | `+0.8591` | `+0.8587` | **`−0.0009 [−0.0064, +0.0029]`** | **G2a PASS** (`≥ −0.015`) |
| | `mse` | `0.2262` | `0.2250` | `+0.0004 [−0.0043, +0.0084]` | Tie |
| | `Var(ŷ)` | `0.6959` | `0.7172` | `+0.0010 [−0.0056, +0.0069]` | **PASS** (`≥ 0.60`) |
| | `peak_err_bpm` | `3.20 bpm` | `3.58 bpm` | **`0.00 [−0.06, +0.11]` bpm** | **G2a PASS** (`≤ +0.50`) |
| | `B1 − np.interp` (`r`) | — | — | **`+0.3146 [+0.2319, +0.4242]`** | **G2a PASS** (`CI > 0`) |
| **`mid` 125/75** (`masked_span`) | `r_masked` | `+0.8210` | `+0.8123` | **`−0.0018 [−0.0050, +0.0060]`** | **G2a PASS** (`≥ −0.015`) |
| | `mse` | `0.3166` | `0.3058` | `+0.0054 [−0.0046, +0.0093]` | Tie |
| | `Var(ŷ)` | `0.7013` | `0.6735` | `−0.0053 [−0.0130, −0.0017]` | **PASS** (`≥ 0.60`) |
| | `peak_err_bpm` | `3.95 bpm` | `4.01 bpm` | **`+0.06 [−0.17, +0.17]` bpm** | **G2a PASS** (`≤ +0.50`) |
| | `B1 − np.interp` (`r`) | — | — | **`+0.3396 [+0.2500, +0.4611]`** | **G2a PASS** (`CI > 0`) |
| **Mode-1 `TIR-200`** | `r_masked` | `+0.3127` | `+0.3324` | **`−0.0029 [−0.0126, +0.0161]`** | **G2b PASS** (`≥ −0.015`) |
| | `mse` | `1.0448` | `0.9977` | `+0.0020 [−0.0223, +0.0134]` | Tie |
| | `Var(ŷ)` | `0.5070` | `0.5152` | `+0.0109 [+0.0033, +0.0239]` | **PASS** (`≥ 0.45`) |
| | `peak_err_bpm` | `4.58 bpm` | `5.41 bpm` | **`+0.17 [−0.11, +0.46]` bpm** | **G2b PASS** (`≤ +0.50`) |
| **Remote `TIR-900`** | `r_masked` | `+0.4850` | `+0.5085` | **`+0.0094 [−0.0061, +0.0384]`** | **G2b PASS** (`≥ −0.015`) |
| | `mse` | `0.8347` | `0.8615` | `−0.0257 [−0.0615, +0.0085]` | Tie |
| | `Var(ŷ)` | `0.5531` | `0.6354` | `+0.0424 [−0.0048, +0.0830]` | **PASS** (`≥ 0.45`) |
| | `peak_err_bpm` | `3.66 bpm` | `3.66 bpm` | **`0.00 [0.00, 0.00]` bpm** | **G2b PASS** (`≤ +0.50`) |
| **Control `TIR-900-rolled`** | `r_masked` | `−0.0075` | `+0.0339` | `+0.0047 [−0.0131, +0.0481]` | Content gap `+0.4746 ≥ +0.20` **PASS** |

All paired correlation and spectral-peak-error CIs straddle `0` with point estimates well inside non-inferiority bounds (`|Δ r_masked| ≤ 0.0094`, `|Δ peak_err_bpm| ≤ 0.17 bpm`).

---

## 5. Gate Summary & Scope Caveats

- **All gates PASS**: G0 (unit suite `1,009/1,009`), G1a (stability), G1b (`3.30×` pure `bf16` / `7.29×` combined speedup), G1c (early val curve within `±3.9%`), G2a (inpainting parity + `np.interp` floor), G2b (Mode-1 & remote parity + rolled control), G2c (`mse_tir` `+0.24%`, VRAM `−25.2%` alloc / `−34.5%` res).
- **Decision**: Promote `ADR-016` to **`Accepted`** for `--amp_dtype bf16` on Ampere+ GPUs (A100/H100/RTX 6000 Blackwell). Keep `--amp_dtype` default at `'none'` so legacy commands remain FP32 bit-identical, and pass `--amp_dtype bf16` explicitly for new multi-fold Stage-2 sweeps (never mix `none` and `bf16` within one k-fold experiment without recording it).
- **Scope caveats**: Validated on Fold-0 `val` Stage-2 pre-training (`tir,resp` with ADR-008 + ADR-017). `fp16` (`GradScaler`) was not benchmarked on A100 because `bf16` already achieves full Tensor Core acceleration without dynamic loss scaling; Stage-3 fine-tuning `bf16` parity remains to be verified separately if enabled there.
