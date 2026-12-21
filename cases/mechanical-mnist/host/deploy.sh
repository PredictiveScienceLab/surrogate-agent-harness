#!/bin/bash
# Copy host/ (entry point, meter, solver) to the cluster root and print the hashes the audit compares against.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=15 -o RemoteCommand=none -o RequestTTY=no)
MM_ROOT="${MM_ROOT:-/scratch/gautschi/your-username/surrogate-skill-p7/mechanical-mnist}"
ssh "${SSH_ARGS[@]}" gautschi "mkdir -p $MM_ROOT/host $MM_ROOT/ledgers"
scp -q "${SSH_ARGS[@]}" "$HERE"/mm_batch.py "$HERE"/mm_meter.py "$HERE"/mm_solver.py gautschi:"$MM_ROOT"/host/
ssh "${SSH_ARGS[@]}" gautschi "cd $MM_ROOT/host && sha256sum mm_batch.py mm_meter.py mm_solver.py"
