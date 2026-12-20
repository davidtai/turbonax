#!/bin/sh
# require_round_tensor.sh <turbonax tree>: the preflight of a box job that builds a pack. It refuses (exit 1) a
# TurboNAX checkout whose HEAD does not contain round_tensor's commit, so a pinned old commit cannot round on the CPU
# (every rounding runs on the GPU from that commit on: tools/quantize/README.md, "Where the rounding runs"). A commit
# the checkout does not have is refused too. Prints ROUND_TENSOR_OK on success.
ROUND_TENSOR_COMMIT=c8c1810186d2dcccdf7ce57ba4937f73db8f541d
T=${1:?usage: require_round_tensor.sh <turbonax tree>}
HEAD_SHA=$(git -C "$T" rev-parse HEAD 2>/dev/null) || { echo "REFUSED: $T is not a git checkout" >&2; exit 1; }
if git -C "$T" merge-base --is-ancestor "$ROUND_TENSOR_COMMIT" "$HEAD_SHA" 2>/dev/null; then
  echo "ROUND_TENSOR_OK $HEAD_SHA contains round_tensor ($ROUND_TENSOR_COMMIT)"
  exit 0
fi
echo "REFUSED: $T at $HEAD_SHA does not contain round_tensor ($ROUND_TENSOR_COMMIT): its rounding may run on the CPU" >&2
exit 1
