"""
Step 38: does the training-free PCA-128-sign code (step 37's surprise winner on SOCOFing) TRANSFER
to a different real corpus, or is it SOCOFing-specific? Decides whether the trained feature-head
still earns its place.

Mirrors step 30's PolyU protocol EXACTLY (same PolyU-trained frozen CNN, same finger-disjoint split,
same conv features, same PCA-512, same code_eer_ci metric), and adds two standard/training-free arms:
  - ITQ          on PCA-512 of conv feats (PCA-128 + rotation)
  - PCA-128-sign (sign of the top-128 principal directions, training-free)
alongside the ortho-thermometer-on-conv arm and the trained feature-head number loaded from
docs/results/polyu-featurehead-<modality>.json (produced by step 30).

Run: python3 38_ablation_generality.py --modality cless
"""
import argparse, json, os
from importlib import import_module
import numpy as np
import torch
from model import FeatureModel

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
OUT = os.path.normpath(os.path.join(HERE, "..", "docs", "results")); IMG, Dc = 224, 128
_p = import_module("30_polyu_featurehead"); eer, code_eer_ci = _p.eer, _p.code_eer_ci
_ca = import_module("12_code_analysis"); fit_itq, itq_codes = _ca.fit_itq, _ca.itq_codes
_q = import_module("23_qat_head"); orthothermo_params, QATHead = _q.orthothermo_params, _q.QATHead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", default="cless")
    ap.add_argument("--ckpt", default="feature_model_polyu_d16.pt")
    ap.add_argument("--pca", type=int, default=512)
    ap.add_argument("--test-frac", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    m = FeatureModel(img=IMG).to(dev); m.load_state_dict(torch.load(f"{DATA}/{args.ckpt}", map_location=dev)); m.eval()
    x = np.load(f"{DATA}/polyu_{args.modality}_224.npy")
    ids = np.load(f"{DATA}/polyu_{args.modality}_ids.npy", allow_pickle=True).astype(str)
    by = {}
    for k, f in enumerate(ids): by.setdefault(f, []).append(k)
    fids = sorted(by, key=lambda s: int(s) if s.isdigit() else s)
    rng = np.random.default_rng(args.seed); rng.shuffle(fids)
    nte = int(len(fids)*args.test_frac); test_f = fids[:nte]; train_f = fids[nte:]

    def conv(idxs, bs=64):
        out = []
        with torch.no_grad():
            for i in range(0, len(idxs), bs):
                xb = torch.from_numpy(x[idxs[i:i+bs]].astype(np.float32)/255.).unsqueeze(1).to(dev)
                f = torch.flatten(m.features(xb), 1); f = f/f.norm(dim=1, keepdim=True); out.append(f.cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    # SAME split/PCA as step 30
    tr_idx = np.array([k for f in train_f for k in by[f]])
    Ctr = conv(tr_idx)
    Xt = torch.tensor(Ctr - Ctr.mean(0), device=dev)
    _, S, V = torch.pca_lowrank(Xt, q=min(args.pca+32, Xt.shape[0]-1, Xt.shape[1]), center=False, niter=4)
    mu = Ctr.mean(0); comp = V[:, :args.pca].T.cpu().numpy().astype(np.float64); del Xt
    proj = lambda F: (F.astype(np.float64) - mu) @ comp.T
    Ptr = proj(Ctr)

    te = [f for f in test_f if len(by[f]) >= 2]
    g_idx = np.array([by[f][0] for f in te]); p_idx = np.array([by[f][j] for f in te for j in range(1, len(by[f]))])
    p_fin = np.array([f for f in te for j in range(1, len(by[f]))])
    Cg, Cp = conv(g_idx), conv(p_idx)
    Pg, Pp = proj(Cg), proj(Cp)

    arms = {}

    def record(name, cg, cp):
        pt, lo, hi, sd = code_eer_ci(cg, cp, p_fin, te)
        meff = float(Dc*Dc/(4*sd*sd)) if sd > 0 else float("nan")
        arms[name] = {"eer": pt, "ci": [lo, hi], "sigma": sd, "m_eff": meff}
        print(f"  {name:12s} EER {pt*100:6.2f}% [{lo*100:.2f},{hi*100:.2f}]  sigma {sd:5.2f}  m_eff {meff:5.1f}", flush=True)

    # A1 ITQ on PCA-512
    mu_i, W_i, R_i = fit_itq(Ptr, Dc, iters=60, seed=0)
    record("itq", itq_codes(Pg, mu_i, W_i, R_i), itq_codes(Pp, mu_i, W_i, R_i))

    # A2 ortho-thermometer on conv-PCA
    W0, b0 = orthothermo_params(Ptr, K=128, Bp=1); head = QATHead(W0, b0).to(dev)
    with torch.no_grad():
        og = (head.logits(torch.tensor(Pg, dtype=torch.float32, device=dev)) > 0).cpu().numpy().astype(np.uint8)
        op = (head.logits(torch.tensor(Pp, dtype=torch.float32, device=dev)) > 0).cpu().numpy().astype(np.uint8)
    record("ortho_conv", og, op)

    # A3 PCA-128 sign (training-free)
    c128 = comp[:128]
    sign = lambda F: (((F.astype(np.float64) - mu) @ c128.T) > 0).astype(np.uint8)
    record("pca128_sign", sign(Cg), sign(Cp))

    # trained feature-head (from step 30)
    fh_path = f"{OUT}/polyu-featurehead-{args.modality}.json"
    fh = json.load(open(fh_path))["feature_head"] if os.path.exists(fh_path) else None

    print(f"\n[generality-polyu-{args.modality}] {len(train_f)} train / {len(te)} test fingers")
    if fh: print(f"  feature-head (step30) EER {fh['eer']*100:.2f}% sigma {fh['sigma']:.2f}")
    payload = {"modality": args.modality, "n_train": len(train_f), "n_test": len(te),
               "arms": arms, "feature_head_step30": fh}
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/ablation-generality-polyu-{args.modality}.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[done] wrote {OUT}/ablation-generality-polyu-{args.modality}.json", flush=True)


if __name__ == "__main__":
    main()
