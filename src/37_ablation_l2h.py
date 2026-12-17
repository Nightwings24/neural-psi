"""
Step 37: Ablation -- objective vs input.

Question: is the feature-head's gain from our co-design OBJECTIVE, or merely from feeding the
richer 25,088-D conv features? Answer by binarising the SAME conv features four ways, at the SAME
128-bit length, on the SAME identity-disjoint SOCOFing test set, and comparing impostor sigma / EER
/ H=0 / effective bits:

  A0  ours      -- trained feature-head (STE + genuine-close + bit-balance + bit-decorrelation)
  A1  ITQ       -- Iterative Quantization (Gong-Lazebnik): PCA-128 + rotation min. quant. error
  A2  ortho     -- training-free ortho-thermometer (metric-aware) on PCA-512 of conv feats
  A3  pca-sign  -- plain sign of the top-128 PCA directions (SimHash-on-principal-axes lower bound)

A1-A3 are standard learning-to-hash / training-free maps; only A0 targets the FLPSI communication
functional. If A1-A3 stay far from A0 on sigma/EER, the gain is the objective, not the input.

Every arm is scored by one identical code-based metric function, so the comparison is like-for-like.
Run: python3 37_ablation_l2h.py
"""
import json, os
from importlib import import_module
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
OUT = os.path.normpath(os.path.join(HERE, "..", "docs", "results"))
D = 128

_fh = import_module("28_qat_featurehead")       # extract_feats (shared conv-feat cache)
_ca = import_module("12_code_analysis")          # fit_itq, itq_codes, eer, eer_ci, hamming_matrix
_qh = import_module("23_qat_head")               # orthothermo_params, QATHead
extract_feats = _fh.extract_feats
fit_itq, itq_codes = _ca.fit_itq, _ca.itq_codes
eer, eer_ci, hamming_matrix = _ca.eer, _ca.eer_ci, _ca.hamming_matrix
orthothermo_params, QATHead = _qh.orthothermo_params, _qh.QATHead


def metrics(gal, prb, name):
    """gal, prb: (n, 128) uint8 bit codes for the n held-out test identities (gal[i],prb[i] genuine)."""
    gal = np.ascontiguousarray(gal.astype(np.uint8)); prb = np.ascontiguousarray(prb.astype(np.uint8))
    H = hamming_matrix(gal, prb).astype(np.float64)        # (n, n); H[i,j] = dist(gal_i, prb_j)
    n = len(H)
    gen = np.diag(H).copy()
    off = ~np.eye(n, dtype=bool)
    imp = H[off]
    e = eer(gen, imp)
    lo, hi = eer_ci(gen, H, n=1000)
    sd = float(imp.std()); h0 = int((imp == 0).sum())
    meff = float(D * D / (4.0 * sd * sd)) if sd > 0 else float("nan")
    r = dict(name=name, eer=float(e), ci95=[lo, hi], imp_mean=float(imp.mean()), imp_sd=sd,
             h0=h0, n_imp=int(imp.size), m_eff=meff)
    print(f"[{name:9s}] EER {e*100:6.3f}% [{lo*100:.3f},{hi*100:.3f}]  sigma {sd:5.2f}  "
          f"H0 {h0:<4d} m_eff {meff:5.1f}", flush=True)
    return r


def pca_fit(train, k):
    """Public PCA map fit on train conv feats (centred). Returns mu, comp (k, 25088)."""
    mu = train.mean(0)
    Xt = torch.tensor((train - mu).astype(np.float32))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = Xt.to(dev)
    U, S, V = torch.pca_lowrank(Xt, q=min(k + 32, Xt.shape[0] - 1, Xt.shape[1]), center=False, niter=4)
    comp = V[:, :k].T.cpu().numpy().astype(np.float64)
    del Xt
    return mu, comp


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r, p, gg, pp = extract_feats()                         # 25,088-D unit-norm conv feats
    train = np.vstack([r, p]).astype(np.float32)
    nte = len(gg)
    print(f"[data] conv feats: train {len(train)}  test identities {nte}  dim {train.shape[1]}", flush=True)
    res = {}

    # ---- A0 ours: load the trained feature-head codes (same te_ids order as gg/pp) ----
    z = np.load(f"{DATA}/qat_codes_feat_final.npz")
    g0, p0 = z["gal"], z["prb"]
    assert len(g0) == nte and len(p0) == nte, f"ours code count {len(g0)}/{len(p0)} != test {nte}"
    res["ours_featurehead"] = metrics(g0, p0, "ours")

    # ---- shared PCA-512 (memory-safe GPU randomized SVD) for all standard arms ----
    # Canonical ITQ is PCA-then-rotate, so running it on the PCA-512 scores is standard and
    # avoids a full 25,088-D SVD (that OOMed CPU RAM). A2/A3 use the same public PCA map.
    mu, comp = pca_fit(train, 512)
    proj = lambda F: (F.astype(np.float64) - mu) @ comp.T
    rP, pP, gP, pPt = proj(r), proj(p), proj(gg), proj(pp)
    trainP = np.vstack([rP, pP])

    # ---- A1 ITQ on PCA-512 scores (its own PCA-128 + rotation) ----
    mu_i, W_i, R_i = fit_itq(trainP, D, iters=60, seed=0)
    res["itq"] = metrics(itq_codes(gP, mu_i, W_i, R_i),
                         itq_codes(pPt, mu_i, W_i, R_i), "ITQ")

    # ---- A2 ortho-thermometer (training-free, metric-aware) on PCA feats ----
    W0, b0 = orthothermo_params(rP, K=128, Bp=1)
    head = QATHead(W0, b0, hidden=0).to(dev)
    with torch.no_grad():
        cg = (head.logits(torch.tensor(gP, dtype=torch.float32, device=dev)) > 0).cpu().numpy().astype(np.uint8)
        cp = (head.logits(torch.tensor(pPt, dtype=torch.float32, device=dev)) > 0).cpu().numpy().astype(np.uint8)
    res["ortho_thermo"] = metrics(cg, cp, "ortho")

    # ---- A3 plain PCA-128 sign (SimHash on principal axes) ----
    comp128 = comp[:128]
    sign = lambda F: (((F.astype(np.float64) - mu) @ comp128.T) > 0).astype(np.uint8)
    res["pca128_sign"] = metrics(sign(gg), sign(pp), "pca-sign")

    os.makedirs(OUT, exist_ok=True)
    payload = {"test_identities": int(nte), "code_bits": D,
               "note": "All arms binarise the SAME 25,088-D conv features at 128 bits on the same "
                       "identity-disjoint SOCOFing test set. Only 'ours' targets the FLPSI "
                       "communication objective; ITQ/ortho/pca-sign are standard/training-free.",
               "arms": res}
    with open(f"{OUT}/ablation-l2h.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[done] wrote {OUT}/ablation-l2h.json", flush=True)


if __name__ == "__main__":
    main()
