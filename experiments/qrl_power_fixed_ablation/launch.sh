#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh" "${1:-train}"
slot=power_af13
test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$CARD"
mode=${1:-train}
case "$mode" in
    train) script=train.py; test -f schedule.json; test "$(cat parity.exit)" = 0 ;;
    score) script=score.py; test -s run/replay.json ;;
    *) exit 2 ;;
esac
test -s "$script"
test ! -e "run/$mode.done" || exit 0
if tmux -L "$slot" has-session -t "=$mode" 2>/dev/null; then exit 0; fi
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,nounits,noheader)
(( free > 5000 ))
for p in $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader); do
    test "$(readlink "/proc/$p/cwd")" = "$PWD"
done
mkdir -p run
tmux -L "$slot" new-session -d -s "$mode" -c "$PWD" \
    "bash -c 'source ./env.sh $mode; exec \"\$V/bin/python\" -B -u $script' >> run/$mode.log 2>&1; r=\$?; echo \$r > run/$mode.exit; if [ \$r -eq 0 ]; then touch run/$mode.done; fi"
echo "GPU 0 $mode started, $free MiB free"
