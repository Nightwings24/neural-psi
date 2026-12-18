# Errata: research logs vs. the camera-ready paper

The Markdown files in this folder are working records, written as the experiments ran
(September to November 2026). Before the camera-ready, we fact-checked the paper by rerunning the
code. That check corrected the figures below. **Where a log disagrees with the paper, the paper
(SPACE 2026, see the [citation](../../README.md#citation)) is authoritative.** The JSON result files are raw
script outputs and are unaffected.

| Claim in the logs | Corrected figure (paper) | Why it changed |
|---|---|---|
| Uniform-model FAR understated **1,550×** (measured 4.578e-2) | **1,522×** (4.495e-2) | The old figure used a 2.88M-pair impostor set. The paper uses the 1,438,800 probe × gallery pairs. |
| Feature head cuts communication **−45%** (4317 → 2377 KB) | **−36%** (3711 → 2377 KB) at N = 5,000 | 4317 KB was a hand-fixed R1 point, (19, 3, 34). R1's cheapest feasible point at t = 3 is (18, 3, 29), which costs 3711 KB. Online bytes = 195.3 + 121.2·T KB at N = 5,000. |
| 3-of-3 multi-finger fusion reaches **0.9% FRR** at a secure 1:N point | Exact-collision rule: 3-of-3 at (6, 3, 18) gives query FAR 2.2e-2 at 10.3% FRR. At (8, 5, 64) it gives 7.1e-3 at 3.5% FRR (≈24 MB). | The 0.9% figure assumed a mismatch-tolerant accept rule. flash-psi does not implement that rule. |
| Communication **7.77 MB** at N = 5,000 (Super-Bit, T = 64) | Unchanged as a Super-Bit figure. The paper compares the feature head (2377 KB) to R1 (3711 KB). | Not an error. It is a different baseline. |

Labels: flash-psi labels live in GF(2^64), and H(ℓ_i) is sent for every record. A deployment
therefore needs 128-bit labels (paper, Section 6).
