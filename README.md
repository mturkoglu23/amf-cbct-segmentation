# Three-dimensional segmentation of the mental and accessory mental foramina in CBCT

This repository contains the code for the study *"Three-dimensional segmentation of the mental and accessory mental foramina in cone-beam computed tomography using an anatomically gated two-network deep learning framework"* (manuscript in preparation).

The proposed framework combines two nnU-Net 3D networks with an anatomical gate and component-level arbitration:

1. **Network A**: a softmax nnU-Net 3D trained with Dice + cross-entropy loss and an added component-level multiple-instance (MIL) recall term (λ = 0.05).
2. **Network B**: a region-based nnU-Net 3D (regions MF ∪ AMF and AMF; sigmoid outputs, BCE + Dice loss).
3. **Fusion and MF gate**: the probabilities of the two networks are averaged. AMF predictions are restricted to a cube of half-width 48 voxels around the predicted mental foramen (MF) in each hemimandible.
4. **Consensus and arbitration**: AMF candidates are the 26-connected components of max(A, B) ≥ 0.3 inside the gate.
   - **Consensus components:** both networks ≥ 0.5; these are accepted.
   - **Disagreement components:** accepted or rejected by a random-forest arbiter (500 trees, 14 component features) trained on out-of-fold candidates.

**Data, annotations and trained weights are not included** (see *Data availability* below). Patients are referred to in the code only by pseudonymous study codes (`hasta_001` … `hasta_050`).

## Pre-specified protocol

`protocol/PROTOKOL.md` (in Turkish) contains the experimental protocol, fixed before the first training run, and the dated change log. The change log records every decision, deviation and additional analysis, including the pre-specification of the locked test procedure before the test set was opened.

## Data availability

The CBCT dataset and annotations are not included. After acceptance of the manuscript, the dataset will be made available through this repository upon reasonable request.

## Requirements

Python 3.11, CUDA 12.8 and the package versions listed in `requirements.txt` (nnU-Net v2.8.1, PyTorch 2.8.0). The custom nnU-Net trainers in `code/amf_trainers.py` must be copied into `nnunetv2/training/nnUNetTrainer/`.

## Notes on the code

- The scripts were written for a single Windows workstation. They contain absolute paths (e.g. `D:/amf_deneyler/...`) and nnU-Net environment variables that must be adapted before use.
- Comments and file names are in Turkish. Some common terms: *hasta* = patient, *kat* = fold, *kapı* = gate, *hakem* = arbiter, *uzlaşı* = consensus, *uyuşmazlık* = disagreement, *kilitli test* = locked test set, *sonuçlar* = results.
- Internal method codes differ from the names used in the manuscript:

| Code in scripts | Manuscript name |
|---|---|
| `F4` (Dataset501, trainer `AMF_nnUNet_MIL005`) | Network A |
| `F1` (Dataset505, region-based) | Network B |
| `F13` | Proposed framework |
| `F8` | Fusion-G (ablation) |
| `F13U` | Consensus (ablation) |
| `F4K` | A-G (ablation) |
| `F5` / `F14` | MIL-trained region-based network / MIL-B (pre-specified alternative configuration) |
| `M1`, `M2`, `M8` | nnU-Net 2D, nnU-Net 3D, nnU-Net ResEnc-M (references) |
| `F1`–`F13` (exploratory candidates) | `C1`–`C13` in Supplementary Table S1 |

## Main scripts (in `code/`)

| Step | Scripts |
|---|---|
| Patient-level data split | `01_hasta_bolme.py` |
| Conversion of sagittal slice stacks to NIfTI volumes | `02_nnunet_veri_hazirla.py` |
| Custom nnU-Net trainers (MIL term, training budget) | `amf_trainers.py` |
| Patient-level evaluation (Dice, NSD, HD95, component detection) | `05_degerlendir.py` |
| MF gate | `16_kapili_degerlendir.py`, `37_kapili_kat.py` |
| Exploratory stage on fold 0 (candidates F1–F13) | `11_`–`34_` |
| Proposed framework applied to each outer fold | `35_f13_kat.py`, `36_bes_kat.sh` |
| Five-fold analysis and statistics | `43_nihai_analiz.py` |
| Locked test inference and analysis | `44_kilitli_test.sh`, `45_kilitli_test_hat.py` |
| Training stability analysis | `46_egitim_kararliligi.py` |
| Post hoc and reviewer analyses | `48_`, `50_`, `56_`, `57_`, `58_`, `59_` |
| Tables, figures and manuscript export | `47_`, `49_`, `51_`–`55_`, `60_`–`62_`, `64_` (dataset overview figure) |
| Post hoc small-component sensitivity analysis | `63_` |

## License

MIT (see `LICENSE`).
