#!/usr/bin/env bash
# Fetch the upstream Blind-Touch code and apply our deployment changes.
#
# The upstream repository (https://github.com/hm-choi/blind-touch) carries no
# licence, so its code is not redistributed here. This script clones it at the
# commit we tested, applies patches/blind-touch.patch (split client notebooks,
# single-cluster server paths, SOCOFing preprocessing), and copies the
# resulting client/, server/ and training/ folders next to the Dockerfiles.
set -euo pipefail

UPSTREAM=https://github.com/hm-choi/blind-touch.git
COMMIT=360de80ba82a01a033c6f9e72c0a49ebb4243b10
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

git clone --quiet "$UPSTREAM" "$TMP/blind-touch"
git -C "$TMP/blind-touch" checkout --quiet "$COMMIT"
git -C "$TMP/blind-touch" apply "$HERE/patches/blind-touch.patch"

for d in client server training; do
  rm -rf "${HERE:?}/$d"
  cp -r "$TMP/blind-touch/$d" "$HERE/$d"
done
find "$HERE"/client "$HERE"/server "$HERE"/training -name .DS_Store -delete
echo "Upstream Blind-Touch @ ${COMMIT:0:7} patched into: client/ server/ training/"
