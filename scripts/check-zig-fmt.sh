#!/usr/bin/env bash
# check-zig-fmt.sh <base> [<head>]: the Zig files that <head> (default HEAD) adds, changes or moves since it left <base>
# must pass `zig fmt --check`. A file that was not formatted there before is only named, also under a new name, so a
# change does not have to reformat it (frozen v1 references, generated tables, older files).
# Test: scripts/test-check-zig-fmt.sh
set -euo pipefail

zig version > /dev/null # without zig, every file would look unformatted before and after
base=$(git merge-base "$1" "${2:-HEAD}")
head=$(git rev-parse --verify "${2:-HEAD}^{commit}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

formatted() { # <commit> <path>
  git show "$1:$2" > "$tmp/file.zig" || exit 2
  zig fmt --check "$tmp/file.zig" > /dev/null
}

# Each entry is a status and a path, or for a moved file a status, the old path and the new path.
git diff -z --name-status --find-renames --diff-filter=AMR "$base" "$head" -- '*.zig' > "$tmp/changed"
bad=0
count=0
while IFS= read -r -d '' status; do
  IFS= read -r -d '' old
  file=$old
  case "$status" in
    A) old="" ;;
    R*) IFS= read -r -d '' file ;;
  esac
  count=$((count + 1))
  if formatted "$head" "$file"; then continue; fi
  if [ -n "$old" ] && ! formatted "$base" "$old"; then
    echo "not formatted before this change either: $file"
    continue
  fi
  echo "not formatted, run: zig fmt $file"
  bad=1
done < "$tmp/changed"
echo "checked $count changed Zig files"
exit "$bad"
