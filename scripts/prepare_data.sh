#!/usr/bin/env bash
# Prepares the HM3D houses for the benchmarks, after scripts/setup.sh:
#
#   1. links the HM3D scenes out of the extracted release archives into $HM3D_ASSET_ROOT;
#   2. materializes each scene under $PACEDNAV_DATA_ROOT (gt/, navmesh/);
#   3. renders the GOAT-Bench image-goal pictures once.
#
#   HM3D_DOWNLOAD_DIR=/path/to/extracted scripts/prepare_data.sh               # every benchmark scene
#   HM3D_DOWNLOAD_DIR=/path/to/extracted scripts/prepare_data.sh 00800-TEEsavR23oF ...
#
# HM3D_DOWNLOAD_DIR holds the extracted HM3D archives (habitat meshes and navmeshes, semantic
# annotations, semantic configs), each in its own directory: the val archives for the val_unseen
# scenes and the train archives for the val_seen and val_seen_synonyms scenes. Without scene
# ids, it prepares every scene there that has a GOAT-Bench val_unseen episode file under
# $GOAT_ROOT or an HM3D val_seen, val_seen_synonyms or val_unseen episode file under
# $HM3D_EPISODES_ROOT. Every step skips work already done.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ -n "${HM3D_DOWNLOAD_DIR:-}" ] || fail "set HM3D_DOWNLOAD_DIR to the directory holding the extracted HM3D archives"
GOAT_ROOT="${GOAT_ROOT:-$HOME/data/goat_bench/hm3d/v1}"
HM3D_EPISODES_ROOT="${HM3D_EPISODES_ROOT:-$HOME/data/ovon/hm3d}"

scenes=("$@")
if [ ${#scenes[@]} -eq 0 ]; then
    # A scene id is <index>-<hash>; the episode files are named <hash>.json.gz.
    mapfile -t hashes < <(
        ls "$GOAT_ROOT"/val_unseen/content/*.json.gz \
            "$HM3D_EPISODES_ROOT"/{val_seen,val_seen_synonyms,val_unseen}/content/*.json.gz \
            2>/dev/null | xargs -r -n 1 basename | sed 's/\.json\.gz$//' | sort -u
    )
    [ ${#hashes[@]} -gt 0 ] || fail "no episode files under $GOAT_ROOT or $HM3D_EPISODES_ROOT"
    mapfile -t scenes < <(
        for hash in "${hashes[@]}"; do
            find -L "$HM3D_DOWNLOAD_DIR" -maxdepth 4 -type d -name "[0-9][0-9][0-9][0-9][0-9]-$hash" \
                -printf '%f\n' -quit
        done | sort -u
    )
    [ ${#scenes[@]} -gt 0 ] || fail "no benchmark scene found under $HM3D_DOWNLOAD_DIR"
fi
echo "${#scenes[@]} scene(s): ${scenes[*]}"

python scripts/datasets/hm3d.py assemble --scenes "${scenes[@]}"
for scene in "${scenes[@]}"; do
    python scripts/datasets/hm3d.py materialize --scene "$scene"
done

if [ -d "$GOAT_ROOT/val_unseen" ]; then
    houses=()
    for scene in "${scenes[@]}"; do houses+=(--house "$scene"); done
    python scripts/render_goat_goals.py --split val_unseen "${houses[@]}"
fi
