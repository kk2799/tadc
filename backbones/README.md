# Encoder pool

Each benchmark uses six frozen audio spaces trained without target-dataset audio (LODO):

| Space | Backbone | Window | Dim | Text side |
|---|---|---|---:|---|
| `clap_l` | `laion/clap-htsat-fused` | 10 s @ 48 kHz | 512 | native |
| `clap_m` | MS-CLAP 2023 (`msclap`) | 10 s @ 48 kHz | 1024 | native |
| `da_clap` | domain-adapted CLAP-L | 10 s @ 48 kHz | 512 | ridge bridge |
| `ssl_cqt_1..3` | SSL ResNet18 on CQT (10 Hz-8 kHz, 30 bins/oct, 289x299) | 10 s | 512 | ridge bridge |

For 30 s segments (ShipsEar, DeepShip), split into three non-overlapping 10 s windows, encode each window, average, and L2-normalize (`embed_public.py --n-windows 3`). For IARA 10 s windows, use `--n-windows 1`.

Text embeddings (`text_embeds.npz`) are extracted from `data/text/<dataset>.json` with both CLAP text encoders:

```bash
python backbones/embed_texts.py --dataset shipsear --out embeddings/shipsear
python backbones/embed_texts.py --dataset deepship --out embeddings/deepship
python backbones/embed_texts.py --dataset iara     --out embeddings/iara
```

Non-native branches project `T_L` via `fit_linear_bridge` (`gamma0=0.02`) using paired unlabeled support audio. Archived `.npz` embeddings for the LODO underwater encoders will be shared after acceptance.
