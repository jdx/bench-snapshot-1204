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
echo "[probe] sizes (apparent bytes, files)"
for p in "$@"; do
  [ -e "$p" ] || { echo "[probe] missing $p"; continue; }
  printf '[probe] %s bytes %s files %s\n' "$(du -sb "$p" | cut -f1)" "$(find "$p" -type f | wc -l)" "$p"
done
echo "[probe] target directories"
find "$target" -mindepth 1 -maxdepth 3 -type d -exec du -sb {} + 2>/dev/null | sort -rn | head -30 | sed 's/^/[probe]   /'
echo "[probe] target files by kind (bytes, files, kind)"
find "$target" -type f -printf '%s %P\n' | awk '{
  n=$2; kind="other"
  if (n ~ /\/deps\/[^\/]*\.rlib$/) kind="deps rlib"
  else if (n ~ /\/deps\/[^\/]*\.rmeta$/) kind="deps rmeta"
  else if (n ~ /\/deps\/[^\/]*\.so$/) kind="deps so"
  else if (n ~ /\/deps\/[^\/]*\.d$/) kind="deps d"
  else if (n ~ /\/deps\/[^\/.]*$/) kind="deps executable"
  else if (n ~ /\/deps\//) kind="deps other"
  else if (n ~ /\/build\/.*\/out\//) kind="build out"
  else if (n ~ /\/build\//) kind="build other"
  else if (n ~ /\.fingerprint\//) kind="fingerprint"
  s[kind]+=$1; c[kind]++
} END { for (k in s) printf "%14d %7d %s\n", s[k], c[k], k }' | sort -rn | sed 's/^/[probe]   /'
echo "[probe] largest target files (bytes, links, path)"
find "$target" -type f -printf '%s %n %P\n' | sort -rn | head -40 | sed 's/^/[probe]   /'
echo "[probe] target bytes in files with more than one link: $(find "$target" -type f -links +1 -printf '%s\n' | awk '{s+=$1;c++} END {print s+0, c+0}')"
echo "[probe] registry"
for d in "$registry"/* "$registry"/*/*; do [ -e "$d" ] && printf '[probe]   %s %s %s\n' "$(du -sb "$d" | cut -f1)" "$(find "$d" -type f | wc -l)" "$d"; done
[ -e "$git" ] && echo "[probe] git $(du -sb "$git" | cut -f1)"
echo "[probe] tool directory"
find "$tool" -mindepth 1 -maxdepth 3 -exec du -sb {} + 2>/dev/null | sort -rn | head -20 | sed 's/^/[probe]   /'
echo "[probe] incremental state by file (bytes, files, kind)"
find "$tool" -path '*incremental*' -type f -printf '%s %f\n' | awk '{
  n=$2; k="other"
  if (n=="dep-graph.bin" || n=="query-cache.bin" || n=="work-products.bin") k=n
  else if (n ~ /\.o$/) k="objects"
  s[k]+=$1; c[k]++
} END { for (k in s) printf "%14d %7d %s\n", s[k], c[k], k }' | sort -rn | sed 's/^/[probe]   /'

existing=()
for p in "$@"; do [ -e "$p" ] && existing+=("$p"); done
lscpu | grep -E '^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket|Model name' | sed 's/^/[probe] /'
zstd --version | sed 's/^/[probe] /'
lsblk -d -o NAME,MODEL,SIZE,ROTA,TYPE 2>/dev/null | sed 's/^/[probe] disk /'
df -B1 --output=source,avail,target / "$target" 2>/dev/null | sed 's/^/[probe] df /'
meminfo() { grep -E 'MemAvailable|^Cached|^Dirty' /proc/meminfo | tr -s ' ' | tr '\n' ' ' | sed 's/^/[probe] /'; echo; }
compress() {
  local label=$1
  shift
  echo "[probe]   $label bytes $(tar -cf - -P "${existing[@]}" 2>/dev/null | "$@" | wc -c)"
}
drop() {
  sync
  sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' || echo "[probe] could not drop caches"
  meminfo
}
warm() { find "${existing[@]}" -type f -print0 | xargs -0 -P "$1" -n 32 cat > /dev/null; }
meminfo
timed "tar read, pages as the build left them" compress "tar only" cat
meminfo
for round in 1 2; do
  timed "warm, round $round: zstdmt (the cache library's program)" compress "zstdmt" zstdmt -q -c
  timed "warm, round $round: zstd -T4" compress "zstd -T4" zstd -T4 -q -c
done
timed "warm: zstd -T3" compress "zstd -T3" zstd -T3 -q -c
drop
timed "cold: tar read" compress "tar only" cat
drop
timed "cold: 4 readers" warm 4
drop
timed "cold: 16 readers" warm 16
drop
timed "cold: tar + zstdmt" compress "zstdmt" zstdmt -q -c
drop
both() {
  warm 16 &
  local reader=$!
  compress "zstd -T4 beside 16 readers" zstd -T4 -q -c
  wait "$reader"
}
timed "cold: tar + zstd -T4 beside 16 readers" both
