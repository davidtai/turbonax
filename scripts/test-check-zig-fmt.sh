#!/usr/bin/env bash
# Test of scripts/check-zig-fmt.sh in a repository of its own.
set -euo pipefail

check="$(cd "$(dirname "$0")" && pwd)/check-zig-fmt.sh"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
cd "$work"
git init -q .
git config user.name test
git config user.email test@example.invalid

# Enough lines that git still sees a move when one of them changes.
good() { for i in 1 2 3 4 5 6 7 8 9; do echo "const a$i = $i;"; done; }
bad() { good; echo "const   b=1;"; }

good > good.zig
bad > old.zig
good > gone.zig
git add . && git commit -qm base
base=$(git rev-parse HEAD)

expect() { # <name> <exit code> <text in the output>
  git add -A && git commit -qm "$1"
  local rc=0
  bash "$check" "$base" > "$work/.git/out" 2>&1 || rc=$?
  if [ "$rc" -ne "$2" ] || ! grep -Fq -- "$3" "$work/.git/out"; then
    echo "FAIL $1: exit $rc, expected $2 and '$3':"
    cat "$work/.git/out"
    exit 1
  fi
  echo "PASS $1"
  git reset -q --hard "$base"
}

good > new.zig;                          expect "a new formatted file" 0 "checked 1 "
bad > new.zig;                           expect "a new unformatted file" 1 "run: zig fmt new.zig"
bad > good.zig;                          expect "a formatted file becomes unformatted" 1 "run: zig fmt good.zig"
echo "const c = 1;" >> old.zig;          expect "a changed file that was unformatted before" 0 "either: old.zig"
mkdir d && git mv old.zig d/moved.zig;   expect "a moved file that was unformatted before" 0 "either: d/moved.zig"
git mv good.zig moved.zig && bad > moved.zig
                                         expect "a moved file that becomes unformatted" 1 "run: zig fmt moved.zig"
git rm -q gone.zig;                      expect "a deleted file" 0 "checked 0 "
bad > "two words é.zig";                 expect "a name with a space and an accent" 1 "run: zig fmt two words é.zig"
echo "const = ;" > broken.zig;           expect "a file that zig cannot read" 1 "run: zig fmt broken.zig"

rc=0
bash "$check" no-such-base > /dev/null 2>&1 || rc=$?
[ "$rc" -gt 1 ] || { echo "FAIL an unknown base: exit $rc"; exit 1; }
echo "PASS an unknown base"
