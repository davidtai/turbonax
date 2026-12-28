#!/usr/bin/env bash
# check-zig-fmt.sh <base> [<head>]: the Zig files that <head> (default HEAD) adds or changes since it left <base> must
# pass `zig fmt --check`. A file that was not formatted there before is only named, so a change does not have to
# reformat it (frozen v1 references, generated tables, older files).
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

git diff --name-only --no-renames --diff-filter=AM "$base" "$head" -- '*.zig' > "$tmp/changed"
bad=0
while IFS= read -r file; do
  if formatted "$head" "$file"; then continue; fi
  if git cat-file -e "$base:$file" 2> /dev/null && ! formatted "$base" "$file"; then
    echo "not formatted before this change either: $file"
    continue
  fi
  echo "not formatted, run: zig fmt $file"
  bad=1
done < "$tmp/changed"
echo "checked $(wc -l < "$tmp/changed" | tr -d ' ') changed Zig files"
exit "$bad"
