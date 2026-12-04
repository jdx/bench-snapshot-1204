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
read_all() { echo "[probe]   tar bytes $(tar -cf - -P "$@" 2>/dev/null | wc -c)"; }
compress() {
  local level=$1
  shift
  echo "[probe]   zstd $level bytes $(tar -cf - -P "$@" 2>/dev/null | zstd -T0 "$level" -q -c | wc -c)"
}
timed "tar read, pages as the build left them" read_all "${existing[@]}"
grep -E 'MemAvailable|^Cached' /proc/meminfo | sed 's/^/[probe] /'
timed "tar read, second pass" read_all "${existing[@]}"
timed "tar + zstd -3 (what the cache library runs)" compress -3 "${existing[@]}"
timed "tar + zstd -1" compress -1 "${existing[@]}"
timed "tar + zstd --fast=3" compress --fast=3 "${existing[@]}"
for p in "${existing[@]}"; do
  timed "tar + zstd -3 of $p" compress -3 "$p"
done
