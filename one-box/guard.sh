#!/usr/bin/env bash
# guard.sh SOCKET MIN_MIB : kills the engine serving on SOCKET when MemAvailable falls below MIN_MIB. Checks 10 times a
# second with shell builtins only, so it needs no new process (and no new memory) when memory is nearly gone.
S=$1 min=$2; exec 9<> <(:)
for _ in $(seq 50); do p=$(pgrep -f "[s]park-engine ds41-serve .*$S") && break; sleep 0.2; done
[ -n "$p" ] || { echo "no engine found"; exit 1; }
for x in $p; do echo 1000 > /proc/$x/oom_score_adj; done   # if the kernel runs out of memory, the engine goes first
echo "$(date +%T) watching $p, limit $min MiB"; low=999999; n=0
while kill -0 ${p%%$'\n'*} 2>/dev/null; do
  while read -r k v _; do [ "$k" = MemAvailable: ] && { a=$((v / 1024)); break; }; done < /proc/meminfo
  if [ "$a" -lt "$min" ]; then kill -9 $p; printf '%(%T)T below %s MiB (%s), engine killed\n' -1 "$min" "$a"; fi
  [ "$a" -lt $((low - 20)) ] && { low=$a; printf '%(%T)T lowest MemAvailable %s MiB\n' -1 "$low"; }
  read -r -t 0.1 -u 9
done; echo "$(date +%T) engine gone"
