# Pipeline source

Library modules plus the numbered experiment scripts, in the order they were run.
Every script writes to `src/data/` (large outputs are git-ignored) and expects to be run from this directory.

## Library modules

| File | What |
|---|---|
| `model.py` | The Siamese CNN. `FeatureModel` (5 conv blocks → FC-16) and `SiameseModel` (the training head). |
| `quantizer.py` | **The contribution.** `NeuralPSIQuantizer` - centre → Super-Bit projection → median threshold → 128-bit code. Pure NumPy, no training. |
| `flpsi_match.py` | Faithful Python port of the flash-psi sub-sampling decision, for fast evaluation without the Rust binary. |
| `flpsi_surrogate.py` | Statistical FPR/FNR model of the FLPSI matcher. |

## Experiment scripts

| Script | Purpose |
|---|---|
| `01_extract.py` / `01b_extract_dir.py` | Build image arrays from SOCOFing (zip / unzipped directory). `01b --img 224` is the one used. |
| `02_train.py` / `train_gpu_224.py` | Train the Siamese CNN. `train_gpu_224.py` is the production run (224 px, 150 epochs). |
| `train_arcface_224.py` | Angular-margin variant. **Kept for reference - it collapses**: 4,800 finger classes cannot be prototypes in a 16-D embedding. |
| `03_eval_eer.py` | Baseline EER on float and naive-sign representations. |
| `recover_head_w1.py` | Recovers the head weights `w1` needed for the (rejected) metric-whitening option. |
| `04_tune_psi.py` / `05_export_psi_input.py` / `06_superbit_export.py` | Operating-point sweep and code export for the protocol. |
| **`07_superbit_eer.py`** | **The accuracy ladder** - float / sign / ITQ / Super-Bit in one run. |
| `08_tier2_fusion.py` | Operating-point re-tune and multi-finger fusion analysis. |
| **`09_realcrypto_validate.py`** | **Real-crypto validation** - pushes actual codes through the real protocol binary and compares against the closed-form model. |
| `10_dim_ablation.py` | EER vs code length (64 / 128 / 256). |
| **`11_operating_point.py`** | **The operating-point frontier** - measures the real impostor Hamming distribution, computes FAR/FRR exactly over a 6,848-point (w, t, θ) sweep, finds the irreducible collision floor, and measures multi-finger fusion. Writes 3 figures. |
| **`12_code_analysis.py`** | **What the code contains** - bit balance, inter-bit dependence, empirical q̂(H) vs the hypergeometric model, ITQ at a matched bit budget, and EER with identity-level bootstrap CIs across all three alteration levels. |
| `13_cnn_figures.py` | Renders the stage-by-stage CNN figures (`docs/figures/0*_*.png`) used by [`docs/cnn-explainer.md`](../docs/cnn-explainer.md). |
| `run_flpsi_match.py` / `benchmark_timing.py` / `show_pipeline.py` | Match verification, timing, and a step-by-step pipeline walkthrough. |

### Round 1: metric-aware bridge (training-free)

| Script | Purpose |
|---|---|
| `14_dim_sweep_eval.py` | Embedding-dimension sweep plus the metric-aware (Euclidean) bridge, in one pass. |
| `15_realcrypto_thermo.py` | Real-crypto validation of the ortho-thermometer code against Super-Bit through the flash-psi binary. |
| `16_bridge_operating_point.py` / `17_bridge_fusion.py` | Exact FAR/FRR operating points and multi-finger fusion, Super-Bit vs ortho-thermometer. |
| `21_bridge_ci.py` | Identity-level bootstrap 95% CI for the EER comparison. |
| `22_fragile_bits.py` | Diagnostic: effective bits, impostor σ, and bit reliability of the 128-bit code. |

### Round 2: quantization-aware feature head (learned)

| Script | Purpose |
|---|---|
| `23_qat_head.py` / `24_qat_e2e.py` | Learned 128-bit head on the 16-D embedding, and end-to-end co-training (both capped by the bottleneck). |
| **`28_qat_featurehead.py`** | **The feature head**: balanced, decorrelated 128-bit code trained on the frozen CNN's 25,088-D conv features. |
| `25_qat_downstream.py` / `26_qat_fusion.py` / `27_qat_realcrypto.py` | Communication at matched operating points, fusion, and real-crypto validation of a learned code. |
| `29_qat_ladder.py` | Accuracy ladder (Altered Easy/Medium/Hard) on held-out identities. |
| `37_ablation_l2h.py` | Ablation on the same conv features: trained head vs ITQ vs ortho-thermometer vs PCA-sign. |

### Generality (other corpora)

| Script | Purpose |
|---|---|
| `18_extract_polyu.py` / `35_extract_polyu_2sess.py` / `36_extract_polyu_seg.py` | PolyU array extraction (cross-sensor, both sessions, with CLAHE + ROI preprocessing). |
| `19_polyu_crosssensor.py` / `20_polyu_train.py` / `33_polyu_samesensor_train.py` / `34_polyu_allpairs.py` | PolyU zero-shot, cross-sensor and same-sensor training, and the Blind-Touch all-pairs protocol. |
| `30_polyu_featurehead.py` / `38_ablation_generality.py` | Feature head and the ablation arms on PolyU. |
| `31_fvc_finetune.py` / `32_deepprint_generality.py` | FVC2002 fine-tune, and a pretrained DeepPrint backbone. |
| `39_readme_figure.py` | The impostor-distribution figure in the top-level README. |

PolyU and FVC2002 are not redistributable. Point the scripts at your copies with
`POLYU_DIR=/path/to/Cross_Fingerprint_Images_Database` and `FVC2002_DIR=/path/to/FVC2002/Dbs`. Script 32 also needs a DeepPrint checkout at `FLX_REPO` (default `../flx_repo`).

## Typical run order

```bash
python 01b_extract_dir.py --img 224                          # dataset -> arrays
python train_gpu_224.py                                      # -> data/feature_model_224.pt
python 07_superbit_eer.py --img 224 --ckpt feature_model_224.pt
python 10_dim_ablation.py
python 09_realcrypto_validate.py --batch 100 --queries 100   # needs the Rust binary
```

Scripts 09 and `benchmark_timing.py` need the `fingerprint` binary - see
[`../crypto/README.md`](../crypto/README.md), or set `FLASH_PSI_BIN`.
