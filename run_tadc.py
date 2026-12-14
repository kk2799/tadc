import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from tadc.core import calibrate_branch, fit_linear_bridge, fuse_hellinger, project_unit_sphere

SPACES = ["clap_l", "clap_m", "da_clap", "ssl_cqt_1", "ssl_cqt_2", "ssl_cqt_3"]

SE_TYPES = [
    "Dredger", "Fishboat", "Motorboat", "Musselboat",
    "Naturalambientnoise", "Oceanliner", "Passengers", "RORO", "Sailboat",
]
SE_TYPE2CLS = {
    "Fishboat": "A", "Musselboat": "A", "Dredger": "A",
    "Motorboat": "B", "Sailboat": "B",
    "Passengers": "C",
    "Oceanliner": "D", "RORO": "D",
    "Naturalambientnoise": "E",
}


def load_iara_splits(csv_path):
    seen, ids, lens = set(), [], []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rid = int(row["ID"])
            if rid in seen:
                continue
            seen.add(rid)
            ids.append(rid)
            v = (row.get("Length") or "").strip()
            lens.append(float(v) if v else float("nan"))
    ids = np.array(ids, dtype=np.int64)
    y = np.array([3 if v != v else (0 if v < 50 else (1 if v < 100 else 2)) for v in lens], dtype=np.int64)
    splits = []
    for rep in range(5):
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42 * rep)
        for tr, rest in skf.split(ids, y):
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42 * rep)
            te_rel, va_rel = next(iter(sss.split(np.zeros(len(rest)), y[rest])))
            splits.append((tr, rest[va_rel], rest[te_rel]))
    return ids, splits


def eval_se_or_ds(dataset, emb_dir, seeds, w=0.08, centering="per_class", cov_mode="full", n_per=100):
    spaces = {}
    y_tr = y_te = None
    for name in SPACES:
        z = np.load(emb_dir / f"{name}.npz", allow_pickle=True)
        spaces[name] = (z["E_tr"], z["E_te"])
        if y_tr is None:
            y_tr, y_te = z["y_tr"], z["y_te"]

    tz = np.load(emb_dir / "text_embeds.npz", allow_pickle=True)
    T_L, T_M, t_labs = tz["T_L"], tz["T_M"], tz["labels"].astype(np.int64)
    n_cls = 9 if dataset == "shipsear" else 4
    s, pca_cap = (0.35, 128) if dataset == "shipsear" else (0.50, 256)
    U_tr = spaces["clap_l"][0]

    accs = []
    for sd in seeds:
        probs = []
        for name in SPACES:
            E_tr, E_te = spaces[name]
            if name == "clap_l":
                T_k = T_L
            elif name == "clap_m":
                T_k = T_M
            else:
                T_k = project_unit_sphere(T_L, fit_linear_bridge(U_tr, E_tr, 0.02))
            probs.append(calibrate_branch(
                E_tr, y_tr.astype(np.int64), E_te, T_k, t_labs, n_cls,
                w=w, s=s, pca_cap=pca_cap, n_per=n_per, C=0.5, seed=sd,
                centering=centering, cov_mode=cov_mode,
            ))
        pred = fuse_hellinger(probs, 0.5).argmax(1)
        if dataset == "shipsear":
            pred5 = np.array([SE_TYPE2CLS[SE_TYPES[i]] for i in pred])
            accs.append(100.0 * float(np.mean(pred5 == y_te)))
        else:
            accs.append(100.0 * float(np.mean(pred == y_te.astype(np.int64))))
    return float(np.mean(accs)), float(np.std(accs))


def eval_iara(emb_dir, splits_csv, seeds, w=0.08, centering="per_class", cov_mode="full", n_per=100):
    spaces = {}
    iid = y_all = None
    for name in SPACES:
        z = np.load(emb_dir / f"{name}.npz", allow_pickle=True)
        E = z["E"]
        mask = z["mask"].astype(bool) if "mask" in z else ~np.isnan(E[:, 0])
        spaces[name] = (E, mask)
        if iid is None:
            iid, y_all = z["iid"].astype(np.int64), z["y"].astype(np.int64)

    tz = np.load(emb_dir / "text_embeds.npz", allow_pickle=True)
    T_L, T_M, t_labs = tz["T_L"], tz["T_M"], tz["labels"].astype(np.int64)
    ymap = {int(r): int(v) for r, v in zip(iid, y_all)}
    ids, folds = load_iara_splits(splits_csv)

    scores = []
    E_ref, _ = spaces["clap_l"]
    for sd in seeds:
        for fi, (tr_i, _, te_i) in enumerate(folds):
            tr_ids, te_ids = set(ids[tr_i].tolist()), set(ids[te_i].tolist())
            trm = np.array([r in tr_ids for r in iid])
            tem = np.array([r in te_ids for r in iid])
            tem_pos = np.where(tem)[0]
            fused = np.zeros((len(tem_pos), 4), dtype=np.float64)

            for name in SPACES:
                E_k, m_k = spaces[name]
                cm = trm & m_k
                if name == "clap_l":
                    T_k = T_L
                elif name == "clap_m":
                    T_k = T_M
                else:
                    T_k = project_unit_sphere(T_L, fit_linear_bridge(E_ref[cm], E_k[cm], 0.02))
                P_k = calibrate_branch(
                    E_k[cm], y_all[cm], E_k[tem & m_k], T_k, t_labs, 4,
                    w=w, s=0.50, pca_cap=256, n_per=n_per, C=0.5, seed=fi + 10 * sd,
                    centering=centering, cov_mode=cov_mode,
                )
                fused[m_k[tem_pos]] += np.sqrt(np.clip(P_k, 0.0, 1.0))

            votes = defaultdict(list)
            for p_, rid in zip(fused.argmax(1), iid[tem]):
                votes[int(rid)].append(int(p_))
            pf = np.array([Counter(v).most_common(1)[0][0] for v in votes.values()])
            yf = np.array([ymap[k] for k in votes])
            scores.append(100.0 * float(balanced_accuracy_score(yf, pf)))
    return float(np.mean(scores)), float(np.std(scores)), len(scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["shipsear", "deepship", "iara"], required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--w", type=float, default=0.08)
    ap.add_argument("--n-per", type=int, default=100)
    ap.add_argument("--centering", choices=["per_class", "global"], default="per_class")
    ap.add_argument("--cov-mode", choices=["full", "diag", "iso"], default="full")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.dataset == "iara":
        csv_p = Path(__file__).resolve().parent / "splits" / "iara_recordings.csv"
        m, s, n = eval_iara(args.emb_dir, csv_p, seeds, args.w, args.centering, args.cov_mode, args.n_per)
        print(f"IARA rec bal acc: {m:.2f} +/- {s:.2f}% ({n} runs)")
    else:
        m, s = eval_se_or_ds(args.dataset, args.emb_dir, seeds, args.w, args.centering, args.cov_mode, args.n_per)
        print(f"{args.dataset}: {m:.2f} +/- {s:.2f}%")
