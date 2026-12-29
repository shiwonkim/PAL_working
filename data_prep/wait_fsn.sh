#!/usr/bin/env bash
set -uo pipefail
L=/home/shiwon/PAL_audio/data_prep/dl_flickr_soundnet.log
MAX=$((60*60)); w=0
while [ "$w" -lt "$MAX" ]; do
    grep -q "FLICKR_SOUNDNET_DL_DONE" "$L" 2>/dev/null && { echo "DL_DONE"; exit 0; }
    grep -qiE "Traceback|!! .*실패" "$L" 2>/dev/null && { echo "ISSUE"; grep -iE "Traceback|실패" "$L" | tail -3; }
    sleep 30; w=$((w+30))
done
echo "TIMEOUT"
