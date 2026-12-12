#!/bin/bash
# usage: wait_gpu.sh <need_mib> <command...>
# Shared GPU: launch only when (a) no other user's compute process holds >1GB and
# (b) free memory >= need + 1.5GB margin, on two consecutive checks 60s apart.
NEED=$1; shift
ME=$(id -un)
ok=0
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  foreign=0
  while IFS=, read -r pid mem; do
    pid=${pid// /}; mem=${mem// /}; mem=${mem%MiB}
    [ -z "$pid" ] && continue
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
    if [ "$owner" != "$ME" ] && [ "${mem:-0}" -gt 1024 ]; then foreign=1; fi
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  if [ "$foreign" -eq 0 ] && [ "$free" -ge $((NEED + 1536)) ]; then ok=$((ok+1)); else ok=0; fi
  echo "$(date '+%F %T') free=${free}MiB foreign_big=${foreign} ok=${ok}" >&2
  [ "$ok" -ge 2 ] && break
  sleep 60
done
echo "$(date '+%F %T') GPU gate passed, launching: $*" >&2
exec "$@"
