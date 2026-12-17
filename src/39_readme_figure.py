"""Impostor Hamming-distance distributions: Super-Bit vs. feature-head code.

Reads the committed Super-Bit codes (src/data/sb_codes_224.npz) and the
feature-head codes written by 28_qat_featurehead.py --tag feat_final
(src/data/qat_codes_feat_final.npz), and draws the figure used in the
top-level README (docs/figures/impostor-distributions.png).

Row i of the gallery and probe arrays is the same finger, so the diagonal of
the gallery x probe distance matrix is genuine and everything else is impostor
(1200 x 1199 = 1,438,800 impostor pairs).

Run from src/:  python 39_readme_figure.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

DATA = "data"
OUT = "../docs/figures/impostor-distributions.png"
D = 128


def hamming(a, b):
    a = a.astype(np.int32)
    b = b.astype(np.int32)
    return a.sum(1)[:, None] + b.sum(1)[None, :] - 2 * a @ b.T


def split(gal, prb):
    m = hamming(gal, prb)
    off = ~np.eye(len(m), dtype=bool)
    return np.diag(m), m[off]


def main():
    sb = np.load(f"{DATA}/sb_codes_224.npz", allow_pickle=True)
    fh = np.load(f"{DATA}/qat_codes_feat_final.npz")
    _, sb_imp = split(sb["enr"], sb["qry"])
    fh_gen, fh_imp = split(fh["gal"], fh["prb"])

    h = np.arange(D + 1)
    ideal = binom.pmf(h, D, 0.5)
    pmf = lambda x: np.bincount(x, minlength=D + 1)[: D + 1] / len(x)

    c_sb, c_fh, c_gen = "#d1495b", "#00798c", "#8d8d8d"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), facecolor="white")
    for ax, log in zip(axes, (False, True)):
        ax.step(h, pmf(sb_imp), where="mid", color=c_sb, lw=1.6,
                label=f"Super-Bit impostors ($\\sigma$ = {sb_imp.std():.2f})")
        ax.step(h, pmf(fh_imp), where="mid", color=c_fh, lw=1.6,
                label=f"Feature-head impostors ($\\sigma$ = {fh_imp.std():.2f})")
        ax.plot(h, ideal, "k--", lw=1.1,
                label=f"Ideal Bin(128, 1/2) ($\\sigma$ = {np.sqrt(D) / 2:.2f})")
        if not log:
            ax.fill_between(h, pmf(fh_gen), step="mid", color=c_gen, alpha=0.35,
                            label="Feature-head genuine pairs")
        ax.set_xlabel("Hamming distance between 128-bit codes")
        ax.set_xlim(0, D)
        ax.spines[["top", "right"]].set_visible(False)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(1e-7, 0.2)
            ax.set_title("Log scale: the left tail sets the false-accept rate", fontsize=10)
        else:
            ax.set_ylabel("Fraction of pairs")
            ax.set_title("Linear scale", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(f"impostor sigma: Super-Bit {sb_imp.std():.2f}, feature head {fh_imp.std():.2f}, "
          f"ideal {np.sqrt(D) / 2:.2f}  ({len(sb_imp):,} SOCOFing test pairs)")
    print(f"impostor pairs at H=0: Super-Bit {(sb_imp == 0).sum()}, feature head {(fh_imp == 0).sum()}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
