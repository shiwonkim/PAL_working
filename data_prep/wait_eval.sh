#!/usr/bin/env bash
set -uo pipefail
L=/home/shiwon/PAL_audio/data_prep/eval_rt2.log
MAX=$((40*60)); w=0
while [ "$w" -lt "$MAX" ]; do
    grep -qiE "Traceback|Error:" "$L" 2>/dev/null && { echo "ERROR"; grep -iE "Traceback|Error" "$L" | tail -5; exit 0; }
    grep -q "EVAL_CLOTHO_DONE" "$L" 2>/dev/null && { echo "DONE: $(grep -m1 EVAL_CLOTHO_DONE "$L")"; exit 0; }
    sleep 30; w=$((w+30))
done
echo "TIMEOUT"
