#!/usr/bin/env bash
# Probe only: what the entry holds and where archiving it spends its time.
set -u
target=$1 registry=$2 git=$3 tool=$4
now() { printf '%s' "${EPOCHREALTIME/./}"; }
timed() {
  local label=$1 start end
  shift
  start=$(now)
  "$@"
  end=$(now)
  printf '[probe] time %s: %d.%02d s\n' "$label" $(((end - start) / 1000000)) $((((end - start) % 1000000) / 10000))
}
echo "[probe] nproc $(nproc)"
grep -E 'MemTotal|MemAvailable|^Cached|^Dirty|^Writeback:' /proc/meminfo | sed 's/^/[probe] /'
existing=()
for p in "$@"; do [ -e "$p" ] && existing+=("$p"); done
lscpu | grep -E '^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Model name' | sed 's/^/[probe] /'
compress() {
  local label=$1
  shift
  echo "[probe]   $label bytes $(tar -cf - -P "${existing[@]}" 2>/dev/null | "$@" | wc -c)"
}
timed "tar read, pages as the build left them" compress "tar only" cat
for round in 1 2 3; do
  timed "warm, round $round: zstdmt" compress "zstdmt" zstdmt -q -c
  timed "warm, round $round: zstd -T4" compress "zstd -T4" zstd -T4 -q -c
done
