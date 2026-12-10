#!/bin/bash
# Monitor OrbDOS Bi CASTEP pipeline progress on zerg (132.248.12.100)
# Usage: ./scripts/castep_soc/monitor_zerg.sh [user@host] [remote_dir]

set -euo pipefail

REMOTE="${1:-isurwars@132.248.12.100}"
REMOTE_DIR="${2:-/opt/bismuth_soc}"

ssh "$REMOTE" "REMOTE_DIR='$REMOTE_DIR' bash -s" <<'EOF'
set -uo pipefail
cd "$REMOTE_DIR" || { echo "Missing $REMOTE_DIR"; exit 1; }

echo "=== $(date) | $(hostname) | $REMOTE_DIR ==="
echo ""
echo "--- SLURM QUEUE ---"
squeue -u "$USER" -o "%.12i %.10P %.12j %.2t %.10M %.10R"

N_CASTEP=$(ls results/*.castep 2>/dev/null | wc -l)
N_BANDS=$(ls results/*.bands 2>/dev/null | wc -l)
N_PDOS=$(ls results/*.pdos_weights results/*.pdos_bin 2>/dev/null | wc -l)
N_TOTAL=$(wc -l < standard_32_seeds.txt 2>/dev/null || echo 0)
N_S64=$(wc -l < standard_64_seeds.txt 2>/dev/null || echo 0)
N_LRG=$(wc -l < large_seeds.txt 2>/dev/null || echo 0)
TOTAL=$((N_TOTAL + N_S64 + N_LRG))

echo ""
echo "--- PROGRESS ($N_CASTEP / $TOTAL frames) ---"
echo "  .castep:       $N_CASTEP"
echo "  .bands:        $N_BANDS"
echo "  .pdos_weights: $N_PDOS"

echo ""
echo "--- ACTIVE JOBS (LATEST SCF) ---"
FOUND_ACTIVE=0
for f in scratch/run_*/*.castep; do
    [ -f "$f" ] || continue
    FOUND_ACTIVE=1
    SEED=$(basename "$f" .castep)
    LAST_SCF=$(grep "<-- SCF" "$f" | tail -n 1 || echo "  (initializing...)")
    echo "  [$SEED] $LAST_SCF"
done
[ "$FOUND_ACTIVE" -eq 0 ] && echo "  (none currently writing .castep)"

echo ""
echo "--- LAST 5 COMPLETED ---"
grep -H "Total time" results/*.castep 2>/dev/null | tail -n 5 || echo "  (none yet)"

echo ""
echo "--- FAILURES ---"
grep -l "\[FAIL\]" logs/*.out 2>/dev/null || echo "  (none)"
EOF
