# Blind-Touch baseline (reproduction)

Our Docker reproduction of **Blind-Touch** (Choi, Woo & Kim, AAAI 2024), the homomorphic-encryption
baseline that Neural-PSI is compared against. It runs the CKKS pipeline (preprocess, train, enroll,
encrypted match) on one machine with three containers: client, main server and one cluster server.

The upstream code at [hm-choi/blind-touch](https://github.com/hm-choi/blind-touch) carries no
licence, so it is **not** copied into this repository. What is here is ours:

| Path | Contents |
|---|---|
| `fetch-upstream.sh` | Clones upstream at the tested commit, applies the patch, and places `client/`, `server/`, `training/` next to the Dockerfiles. |
| `patches/blind-touch.patch` | Our changes: enrol/authenticate notebooks split out of the client notebook, single-cluster server paths, SOCOFing preprocessing script. |
| `docker/`, `docker-compose.yml` | Base and per-service images, shared volume for keys and ciphertexts. |
| `docs/` | Setup notes, the end-to-end reproduction guide, how it works, and the implementation report. |

## Quick start

```bash
./fetch-upstream.sh
docker build -t blindtouch-base:latest -f docker/Dockerfile.base .
docker compose build
```

Then follow [`docs/reproduce.md`](docs/reproduce.md) from Step 2. The dataset (SOCOFing) is
downloaded separately into `dataset/`.
