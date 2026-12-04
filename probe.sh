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
# Which program goes first alternates from round to round, and the first one
# of all alternates with the job's trial number, so that neither always reads
# pages the other has just read. Each line says where in its round it ran.
mt() { timed "warm, round $1, ran $2: zstdmt" compress "zstdmt" zstdmt -q -c; }
t4() { timed "warm, round $1, ran $2: zstd -T4" compress "zstd -T4" zstd -T4 -q -c; }
for round in 1 2 3 4; do
  if [ $(((round + ${MBX_ACTION_SAVE_PROBE_TRIAL:-0}) % 2)) -eq 1 ]; then
    mt "$round" first
    t4 "$round" second
  else
    t4 "$round" first
    mt "$round" second
  fi
done
