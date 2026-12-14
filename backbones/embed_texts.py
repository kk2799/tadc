import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def load_texts(dataset):
    lib = json.loads((ROOT / "data" / "text" / f"{dataset}.json").read_text(encoding="utf-8"))
    names = list(lib["classes"].keys())
    texts, labels = [], []
    for cid, cname in enumerate(names):
        ps = lib["classes"][cname]
        texts.extend(ps)
        labels.extend([cid] * len(ps))
    return texts, np.array(labels, dtype=np.int64), np.array(names)


def encode_clap_l(texts, device="cpu", batch_size=48):
    from transformers import ClapModel, ClapProcessor

    ckpt = "laion/clap-htsat-fused"
    proc = ClapProcessor.from_pretrained(ckpt)
    model = ClapModel.from_pretrained(ckpt, torch_dtype=torch.float32).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            inp = proc(text=texts[i:i + batch_size], return_tensors="pt", padding=True)
            f = model.get_text_features(
                input_ids=inp["input_ids"].to(device),
                attention_mask=inp["attention_mask"].to(device),
            ).float()
            out.append(F.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def encode_clap_m(texts, use_cuda=False, batch_size=64):
    from msclap import CLAP

    cl = CLAP(version="2023", use_cuda=use_cuda)
    cl.clap.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            out.append(F.normalize(cl.get_text_embeddings(texts[i:i + batch_size]).float(), dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["shipsear", "deepship", "iara"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    texts, labels, names = load_texts(args.dataset)
    T_L = encode_clap_l(texts, device=args.device)
    T_M = encode_clap_m(texts, use_cuda=args.device.startswith("cuda"))

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "text_embeds.npz", T_L=T_L, T_M=T_M, labels=labels, class_names=names)
    print(args.dataset, T_L.shape, T_M.shape)
