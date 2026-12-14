import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def fit_linear_bridge(U_tr, V_tr, gamma0=0.02):
    Uc = (U_tr - U_tr.mean(0, keepdims=True)).astype(np.float64)
    Vc = (V_tr - V_tr.mean(0, keepdims=True)).astype(np.float64)
    n = max(float(len(Uc)), 1.0)
    cov_u = (Uc.T @ Uc) / n + float(gamma0) * np.eye(Uc.shape[1])
    return ((Vc.T @ Uc) / n) @ np.linalg.inv(cov_u)


def project_unit_sphere(T_ref, W, eps=1e-12):
    Z = T_ref.astype(np.float64) @ W.T
    return Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), eps, None)


def default_scale_and_pca(n_support):
    return (0.35, 128) if n_support < 1000 else (0.50, 256)


def calibrate_branch(
    E_tr, y_tr, E_te, T_k, text_labels, n_classes,
    w=0.08, s=None, pca_cap=None, n_per=100, C=0.5, seed=0,
    centering="per_class", cov_mode="full",
):
    if s is None or pca_cap is None:
        s_def, pca_def = default_scale_and_pca(len(E_tr))
        s = s_def if s is None else s
        pca_cap = pca_def if pca_cap is None else pca_cap

    present = sorted(set(int(v) for v in y_tr))
    gmap = {g: i for i, g in enumerate(present)}
    y_loc = np.array([gmap[int(v)] for v in y_tr], dtype=np.int64)
    d = E_tr.shape[1]

    mus = np.stack([E_tr[y_loc == i].mean(0) for i in range(len(present))])
    Xc = np.concatenate([E_tr[y_loc == i] - mus[i] for i in range(len(present))])
    cov = (Xc.T @ Xc) / max(len(Xc) - len(present), 1) + 1e-6 * np.eye(d)

    if cov_mode == "full":
        L = np.linalg.cholesky(cov)
    elif cov_mode == "diag":
        L = np.diag(np.sqrt(np.clip(np.diag(cov), 1e-12, None)))
    elif cov_mode == "iso":
        L = np.sqrt(max(float(np.trace(cov)) / d, 1e-12)) * np.eye(d)
    else:
        raise ValueError(cov_mode)

    keep = np.array([int(c) in gmap for c in text_labels])
    Tx = T_k[keep].astype(np.float64)
    t_loc = np.array([gmap[int(c)] for c in text_labels[keep]], dtype=np.int64)

    if w > 0.0:
        if centering == "per_class":
            cmeans = np.stack([Tx[t_loc == i].mean(0) for i in range(len(present))])
            off = w * (Tx - cmeans[t_loc])
        elif centering == "global":
            off = w * (Tx - Tx.mean(0, keepdims=True))
        else:
            raise ValueError(centering)
    else:
        off = 0.0

    rng = np.random.default_rng(seed)
    P = np.repeat(mus[t_loc] + off, n_per, axis=0)
    P = P + s * (rng.standard_normal((len(P), d)) @ L.T)
    P = P / np.clip(np.linalg.norm(P, axis=1, keepdims=True), 1e-8, None)
    y_syn = np.repeat(t_loc, n_per)

    n_comp = max(1, min(pca_cap, len(E_tr) - 1, len(P) - 1, d))
    pca = PCA(n_components=n_comp, random_state=0).fit(P)
    Xp, Xte = pca.transform(P), pca.transform(E_te)

    sc = StandardScaler().fit(Xp)
    clf = LogisticRegression(C=C, max_iter=600, tol=1e-3).fit(sc.transform(Xp), y_syn)
    pe = clf.predict_proba(sc.transform(Xte))

    probs = np.zeros((len(E_te), n_classes), dtype=np.float64)
    for j, c in enumerate(clf.classes_):
        probs[:, present[int(c)]] += pe[:, j]
    return probs


def fuse_hellinger(branch_probs, power=0.5):
    return sum(np.power(np.clip(p, 0.0, 1.0), power) for p in branch_probs)


def run_tadc_pool(
    spaces, space_order, y_tr, T_ref_L, T_ref_M, text_labels, n_classes,
    ref_space_L="clap_l", ref_space_M="clap_m", gamma0=0.02,
    w=0.08, s=None, pca_cap=None, n_per=100, C=0.5, seed=0,
    centering="per_class", cov_mode="full",
):
    U_tr = spaces[ref_space_L][0]
    branch_probs = {}
    for name in space_order:
        E_tr, E_te = spaces[name]
        if name == ref_space_L:
            T_k = T_ref_L
        elif name == ref_space_M:
            T_k = T_ref_M
        else:
            W = fit_linear_bridge(U_tr, E_tr, gamma0=gamma0)
            T_k = project_unit_sphere(T_ref_L, W)
        branch_probs[name] = calibrate_branch(
            E_tr, y_tr, E_te, T_k, text_labels, n_classes,
            w=w, s=s, pca_cap=pca_cap, n_per=n_per, C=C, seed=seed,
            centering=centering, cov_mode=cov_mode,
        )
    return fuse_hellinger(branch_probs.values(), power=0.5), branch_probs
