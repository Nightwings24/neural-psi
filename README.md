# Distribution-Matched Codes for Fuzzy-PSI Fingerprint Authentication

[![Paper](https://img.shields.io/badge/paper-SPACE%202026-1f6feb)](paper/paper.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)

Code, data and results for our SPACE 2026 paper. **Read the paper:** [`paper/paper.pdf`](paper/paper.pdf)

This repository builds privacy-preserving fingerprint authentication without homomorphic encryption.
The client turns a fingerprint into a 128-bit code. The server holds one 16-byte code per enrolled
finger. **Fuzzy-labelled private set intersection (FLPSI)** then gives the client the matched
record's label, or a reject. The server sees no fingerprint, no embedding and no code.

```mermaid
flowchart LR
  subgraph Client device
    F[Fingerprint image] --> C[Siamese CNN<br/>plaintext]
    C --> H[Binariser<br/>feature head]
    H --> X[128-bit code]
  end
  subgraph Server
    DB[(N enrolled codes<br/>16 B each + label)]
  end
  X <-->|"FLPSI: mOPRF, vector ring-OLE,<br/>Shamir-shared labels"| DB
  X --> R([Client learns the matched<br/>label, or reject])
```

## Main result: the binariser sets the cost

FLPSI matches codes under Hamming distance. Both its false-accept rate and its online communication
depend on one quantity: how impostor Hamming distances are distributed. The usual parameter
analysis assumes they follow Binomial(128, ½), with σ = 5.66.

The Super-Bit hashing used by earlier FLPSI work has the assumed mean of 64, but its
**σ is 20.11, 3.6× wider**. The analysis therefore understates the per-record false-accept rate
**1,522-fold**. We prove that, for independently drawn codes of mean d/2, this excess variance is
exactly a sum of squared inter-bit correlations. Balanced, decorrelated bits are therefore the
design objective for any sub-sample/threshold fuzzy-PSI matcher.

![Impostor Hamming distributions: Super-Bit vs feature head vs Binomial ideal](docs/figures/impostor-distributions.png)

## Results

These are SOCOFing same-sensor results on held-out identities. Every code is 128 bits and every
row uses the same FLPSI backend. The EER intervals are identity-bootstrap 95% CIs (paper,
Section 7).

| Binariser | EER, Altered-Easy | EER, Altered-Hard | Impostor σ (ideal 5.66) | Effective bits |
|---|---|---|---|---|
| Super-Bit LSH (prior FLPSI work) | 1.89% [1.57, 2.22] | 7.04% | 20.11 | 10 |
| R1: metric-aware ortho-thermometer (training-free) | 0.87% [0.62, 0.99] | 4.10% | 14.60 | 18 |
| **R2: quantisation-aware feature head (learned)** | **0.17% [0.06, 0.26]** | **2.18%** | **6.72** | **90.7** |

- **Less communication.** At matched per-record targets, the feature head needs **36% less online
  communication** than R1's cheapest feasible point: 3711 KB down to 2377 KB at N = 5,000.
- **Checked on the real protocol.** We ran the codes through the actual cryptographic binary. The
  measured per-record FAR (0.80% at 97.0% TAR) is within sampling error of the closed-form
  prediction.
- **Ablation.** ITQ, a standard quantisation-error objective, gets the same input features but
  reaches only σ = 15.99 and 0.94% EER. So the gain comes from the objective, not from richer input.
  A training-free PCA-128 sign code also meets the objective (σ = 5.64, 0.064% EER on SOCOFing). On
  PolyU, the trained head leads
  ([`docs/results/ablation-l2h.md`](docs/results/ablation-l2h.md)).
- **Only Super-Bit collides.** Super-Bit has 2 impostor pairs at Hamming distance 0, out of
  1,438,800. The feature head has none.
- **Other corpora.** On PolyU and FVC2002 the σ reduction persists. The accuracy gain depends on
  the corpus.

### Compared with Blind-Touch (homomorphic encryption)

| | Blind-Touch (CKKS) | This work (FLPSI) |
|---|---|---|
| SOCOFing EER | 0.7% (their protocol) | **0.17%** (our split) |
| Deployment | client + main server + 3 cluster servers | **client + 1 server** |
| Template per user | ≈1.67 KB | **16 B** |
| Server-held evaluation key | 117 MB Galois key | **none** |
| Online communication, N = 5,000 | **856 KB** query + ≈0.26 MB result | 2377 KB (+ ≈3.9 MB offline garbled circuits) |
| Online latency, N = 5,000 | **0.65 s** on 4 servers | 4.0 s, single thread, 1 host |
| Client learns | a match score | the matched label and its collision sets |

Blind-Touch still wins on communication and latency at this scale.

**Scope.** We assume a semi-honest adversary. The stored code is a bearer credential at rest, so a
server breach allows impersonation. Section 6 of the paper covers this case, the explicit leakage,
and an ISO/IEC 24745 assessment. SOCOFing probes are synthetic alterations of the enrolment
capture, which makes it an easy corpus.

## Quick start

```bash
git clone https://github.com/Nightwings24/neural-psi.git && cd neural-psi
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # the CPU build is enough
pip install -r requirements.txt

cd src
python 39_readme_figure.py   # impostor σ 20.11 -> 6.72; draws the figure above
python 22_fragile_bits.py    # effective bits of the 128-bit code
python 21_bridge_ci.py       # EER 1.89% -> 0.87% with bootstrap CIs
```

These three scripts run in under a minute on the cached codes and embeddings committed in
`src/data/`. They need no dataset.

**Full reproduction.** Download [SOCOFing](https://www.kaggle.com/datasets/ruizgara/socofing) into
`dataset/SOCOFing/`. Then run the numbered scripts in [`src/`](src/README.md), in order:

| Stage | Scripts |
|---|---|
| Train the CNN | `01b_extract_dir.py --img 224`, `train_gpu_224.py` |
| Super-Bit baseline | `07_superbit_eer.py`, `11_operating_point.py`, `12_code_analysis.py` |
| R1 ortho-thermometer | `14` to `17`, `21`, `22` |
| R2 feature head | `28_qat_featurehead.py`, then `25`, `26`, `29`, `37` |
| Generality (PolyU, FVC2002) | `18` to `20`, `30` to `36`, `38` |

Real-cryptography runs (`09`, `15`, `27`) need the `fingerprint` binary. To build it, see
[`crypto/README.md`](crypto/README.md).

## Repository layout

| Path | Contents |
|---|---|
| [`paper/`](paper/) | Camera-ready LaTeX source and PDF |
| [`src/`](src/README.md) | Library modules (`model.py`, `quantizer.py`, `flpsi_match.py`) and the numbered experiments `01`-`39` |
| [`docs/results/`](docs/results/) | Every measured number as JSON/Markdown, written by the scripts. Start with [`RESULTS-SUMMARY.md`](docs/results/RESULTS-SUMMARY.md) |
| [`docs/`](docs/) | Explainers: [quantisation bridge](docs/quantization-bridge.md), [CNN](docs/cnn-explainer.md), [validation](docs/validation-and-evaluation.md), [architecture diagram](docs/architecture.html) |
| [`crypto/`](crypto/) | Patch and driver for the [flash-psi](https://github.com/kc1212/flash-psi) FLPSI implementation (upstream not vendored) |
| [`demo/`](demo/) | Streamlit walkthrough of the whole pipeline on the real trained model (Super-Bit code) |
| [`baseline-blind-touch/`](baseline-blind-touch/) | Docker reproduction of the Blind-Touch HE baseline |

## Citation

```bibtex
@inproceedings{chattopadhyay2026distribution,
  title     = {Distribution-Matched Codes for Fuzzy-{PSI} Fingerprint Authentication},
  author    = {Chattopadhyay, Ayan and Chauhan, Amit Kumar and Prusti, Prabhudutta and Upadhyay, Rohitkumar R.},
  booktitle = {Security, Privacy, and Applied Cryptographic Engineering (SPACE 2026)},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2026},
  note      = {To appear}
}
```

## Authors

- **Ayan Chattopadhyay** and **Amit Kumar Chauhan**: QNu Labs, Bengaluru, India
- **Prabhudutta Prusti**: Indian Institute of Technology Patna, India
- **Rohitkumar R. Upadhyay** (corresponding author): Univ Rennes, Inria, CNRS, IRISA, France

**Contributors:** Rineet Pandey and Ayan Shil worked on the original QNu Labs internship project
that this work grew from.

## Built on

- **Blind-Touch**: Choi, Woo and Kim, AAAI 2024. The CNN architecture and the HE baseline.
- **Fuzzy-labelled PSI**: Uzun et al., USENIX Security 2021 (definition); Bui and Cong, CANS 2025
  (the vector ring-OLE construction and the flash-psi implementation we use).
- **Super-Bit LSH**: Ji et al., NIPS 2012.
- **SOCOFing**: Shehu et al., 2018. **PolyU** contactless-to-contact: Lin and Kumar, IEEE TIP 2018.
  **FVC2002**: Maio et al.

## License

The code is under the MIT license (see [LICENSE](LICENSE)). The datasets, the trained weights
derived from them, and third-party components keep their own terms.
