# TADC

Code, text descriptions, and splits for *Text-Anchored Distribution Calibration for Underwater Acoustic Target Recognition* (under review).

TADC calibrates L2-regularized logistic regression classifiers on top of six frozen audio encoders (two public CLAP encoders, one domain-adapted CLAP encoder, and three self-supervised CQT ResNet18 encoders pretrained leave-one-dataset-out). For branches without a native text encoder, a linear ridge mapping fitted on paired unlabeled audio projects CLAP-L text descriptions into the target space. Each class is sampled around its empirical audio mean with per-class centered text offsets and a shared pooled within-class covariance, then test posteriors are combined by square-root pooling. Text encoders and bridges are only used offline during calibration; test inference uses audio only.

## Results

Shared hyperparameters across all three datasets (`gamma0=0.02`, `M=32`, `w=0.08`, `n_per=100`, `C=0.5`; `s=0.35, d_pca=128` for N < 1000 and `s=0.50, d_pca=256` otherwise):

| Dataset | Protocol / metric | TADC (100%) | TADC (25% segs) | Shrinkage LDA | CQT ResNet18 |
|---|---|---:|---:|---:|---:|
| ShipsEar | 61/20 recording-disjoint, 30 s seg acc | 86.90 ± 0.34 | 80.00 ± 1.67 | 81.03 | 75.17 ± 1.41 |
| DeepShip | 456/153 file-disjoint, 30 s seg acc | 78.47 ± 0.23 | 77.58 ± 0.69 | 78.21 | 77.43 ± 0.30 |
| IARA | official 5x2 CV, recording bal acc | 70.26 ± 1.46 | 69.12 ± 1.80 | 69.73 ± 1.11 | 68.03 ± 1.85 |

## Files

```
tadc/core.py                  bridge, distribution calibration, sqrt fusion
run_tadc.py                   evaluation script (ShipsEar / DeepShip / IARA)
backbones/embed_public.py     CLAP-L and CLAP-M audio embedding extraction
backbones/embed_texts.py      CLAP-L and CLAP-M text embedding extraction
backbones/README.md           encoder pool notes
data/text/*.json              32 descriptions per class (ShipsEar 288, DeepShip 128, IARA 128)
splits/*.csv                  train/test recording IDs and IARA 5x2 CV metadata
```

## Setup

```bash
pip install -r requirements.txt
```

Feature extraction (`backbones/`) additionally requires `torch`, `transformers`, `msclap`, and `soundfile`.

## Usage

Place the six per-encoder `.npz` files (`clap_l.npz`, `clap_m.npz`, `da_clap.npz`, `ssl_cqt_1.npz`, `ssl_cqt_2.npz`, `ssl_cqt_3.npz`) and `text_embeds.npz` under `embeddings/<dataset>/`. Archived feature embeddings for reproducing the paper tables will be released upon acceptance.

```bash
python run_tadc.py --dataset shipsear --emb-dir embeddings/shipsear --seeds 0,1,2,3,4
python run_tadc.py --dataset deepship --emb-dir embeddings/deepship --seeds 0,1,2,3,4
python run_tadc.py --dataset iara --emb-dir embeddings/iara --seeds 0,1,2
```

Ablation options:

```bash
python run_tadc.py --dataset deepship --emb-dir embeddings/deepship --centering global
python run_tadc.py --dataset deepship --emb-dir embeddings/deepship --w 0.0
python run_tadc.py --dataset shipsear --emb-dir embeddings/shipsear --cov-mode diag
python run_tadc.py --dataset shipsear --emb-dir embeddings/shipsear --cov-mode iso
```

## Data and splits

Raw recordings are available from the original dataset releases: ShipsEar (Santos-Dominguez et al., 2016), DeepShip (Irfan et al., 2021), and IARA (da Silva et al., 2025).

- `splits/shipsear_train_test.csv`: 61 train / 20 test recordings across the 9 fine-grained types (mapped to classes A-E at evaluation).
- `splits/deepship_test_ids.csv`: 153 test file IDs (remaining 456 files are train; 30 s segments with 15 s hop).
- `splits/iara_recordings.csv`: 1,706 recordings for the official 5x2 recording-disjoint split.
- `data/text/*.json`: 32 distinct descriptions per class, drafted with Google Gemini and reviewed manually.
