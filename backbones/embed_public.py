import argparse
import csv
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

SR = 48000
WIN = SR * 10


def load_windows(wav_path, n_windows=3):
    y, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        g = gcd(SR, sr)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    need = n_windows * WIN
    if len(y) < need:
        y = np.pad(y, (0, need - len(y)))
    return [y[w * WIN:(w + 1) * WIN] for w in range(n_windows)]


def pool_windows(embs, n_windows):
    x = embs.reshape(len(embs) // n_windows, n_windows, -1).mean(1)
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


def embed_clap_l(paths, n_windows, device="cpu", batch_size=16):
    from transformers import ClapModel, ClapProcessor

    ckpt = "laion/clap-htsat-fused"
    proc = ClapProcessor.from_pretrained(ckpt)
    model = ClapModel.from_pretrained(ckpt, torch_dtype=torch.float32).to(device).eval()

    wavs = [w for p in paths for w in load_windows(p, n_windows)]
    out = []
    with torch.no_grad():
        for i in range(0, len(wavs), batch_size):
            inp = proc(audio=wavs[i:i + batch_size], sampling_rate=SR, return_tensors="pt", padding=True)
            inp = {k: v.to(device) for k, v in inp.items() if k in ("input_features", "is_longer")}
            out.append(F.normalize(model.get_audio_features(**inp).float(), dim=-1).cpu().numpy())
    return pool_windows(np.concatenate(out), n_windows)


def embed_clap_m(paths, n_windows, use_cuda=False, batch_size=32):
    from msclap import CLAP

    cl = CLAP(version="2023", use_cuda=use_cuda)
    cl.clap.eval()

    wavs = [w for p in paths for w in load_windows(p, n_windows)]
    out = []
    with torch.no_grad():
        for i in range(0, len(wavs), batch_size):
            out.append(F.normalize(cl.get_audio_embeddings(wavs[i:i + batch_size]).float(), dim=-1).cpu().numpy())
    return pool_windows(np.concatenate(out), n_windows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--branches", nargs="+", default=["clap_l", "clap_m"], choices=["clap_l", "clap_m"])
    ap.add_argument("--n-windows", type=int, default=3)  # 3 for 30s (SE/DS), 1 for 10s (IARA)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    paths, labels, splits = [], [], []
    with open(args.manifest, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            paths.append(row["path"])
            labels.append(int(row["label"]))
            splits.append(row["split"].strip())
    y = np.array(labels, dtype=np.int64)
    is_te = np.array([s == "test" for s in splits])

    args.out.mkdir(parents=True, exist_ok=True)
    for br in args.branches:
        if br == "clap_l":
            E = embed_clap_l(paths, args.n_windows, device=args.device)
        else:
            E = embed_clap_m(paths, args.n_windows, use_cuda=args.device.startswith("cuda"))
        np.savez(args.out / f"{br}.npz", E_tr=E[~is_te], y_tr=y[~is_te], E_te=E[is_te], y_te=y[is_te])
        print(br, E.shape)
