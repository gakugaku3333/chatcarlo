#!/bin/bash
# Archive a finished run directory (outside the repo) into a verified .tar.zst, then move the
# original to the Trash. Lossless: extraction restores the same bytes, so recorded SHA256 values
# (manifests, pilot locks, checkpoints) still verify after restoring.
#
#   scripts/archive_run.sh <dir> [<archive_dir>]
#     default archive_dir: ~/.cache/chatcarlo/archive
#   restore:  zstd -dc <archive>.tar.zst | tar -xf - -C "$(cat <archive>.origin)"
#   (<label>.origin holds the original parent directory; the archive holds the directory itself)
#
# Steps: (1) SHA256 of every file, (2) tar | zstd -19, (3) extract into a temporary directory and
# compare every hash, (4) only if all match, mv the original to ~/.Trash (never rm).
# Step 0 refuses when repository code or records name the directory (tests, freeze records such as
# p9a/protected_start.json, default paths). Missed three times by hand (lessons_learned 2026-10-16,
# 11-03, 12-07). After checking every hit (and deciding how each reader copes), rerun with
# ARCHIVE_REFS_CHECKED=1.
set -euo pipefail
src=$(cd "$1" && pwd); parent=$(dirname "$src"); name=$(basename "$src")
repo=$(cd "$(dirname "$0")/.." && pwd)
case "$src" in
  "$repo"/*) rel=${src#$repo/} ;;
  "$HOME/.cache/chatcarlo"/*) rel=${src#$HOME/.cache/chatcarlo/} ;;
  *) rel=$name ;;
esac
hits=$(cd "$repo" && grep -rlF "$rel" --include='*.py' --include='*.sh' --include='*.json' \
  --include='*.ipynb' --exclude-dir=.venv --exclude-dir=.git . 2>/dev/null || true)
if [ -n "$hits" ] && [ "${ARCHIVE_REFS_CHECKED:-0}" != 1 ]; then
  echo "refuse: files in the repository name $rel:"; echo "$hits" | sed 's/^/  /'
  echo "check each reader (run the full test suites with the directory moved aside), then rerun with ARCHIVE_REFS_CHECKED=1"
  exit 1
fi
dest=${2:-$HOME/.cache/chatcarlo/archive}; mkdir -p "$dest"
label=$(echo "$rel" | tr '/' '_')
archive="$dest/$label.tar.zst"; sums="$dest/$label.sha256"; origin="$dest/$label.origin"
[ -e "$archive" ] && { echo "refuse: $archive exists"; exit 1; }
(cd "$parent" && find "$name" -type f -print0 | sort -z | xargs -0 shasum -a 256) > "$sums"
(cd "$parent" && tar -cf - "$name") | zstd -19 -T2 -q -o "$archive"
printf '%s\n' "$parent" > "$origin"
tmp=$(mktemp -d "$dest/.verify.XXXXXX")
zstd -dc "$archive" | tar -xf - -C "$tmp"
(cd "$tmp" && shasum -a 256 -c --quiet "$sums") || { echo "verify FAILED; original kept"; exit 1; }
n=$(wc -l < "$sums" | tr -d ' ')
mv "$tmp" "$HOME/.Trash/archive_verify_${label}_$(date +%Y%m%d%H%M%S)"
mv "$src" "$HOME/.Trash/${label}_$(date +%Y%m%d%H%M%S)"
echo "archived $n files: $(du -h "$archive" | cut -f1) $archive (original moved to Trash)"
