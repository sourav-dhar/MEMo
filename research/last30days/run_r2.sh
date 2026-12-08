#!/bin/bash
cd /Users/sourav/Workspace/MEMo/research/last30days
export LAST30DAYS_NATIVE_SEARCH=1 LAST30DAYS_MEMORY_DIR="$PWD"
SK=/Users/sourav/.agents/skills/last30days
run() { n=$1; t=$2; shift 2
  timeout 420 python3 $SK/scripts/last30days.py "$t" --plan plans/$n.json "$@" --emit=compact --save-dir="$PWD" --save-suffix=${n}-r2 > $n-r2-compact.md 2> $n-r2-stderr.log
  echo "$n-r2 exit=$?" >> batch2.log; }
: > batch2.log
run manutd "Manchester United" --subreddits=soccer,PremierLeague --dedicated-subreddits=reddevils
run nvidia "Nvidia Jensen Huang" --subreddits=nvidia,technology,stocks
run cricket "Gautam Gambhir India cricket" --subreddits=Cricket,indiancricket
run epl "Premier League" --subreddits=soccer,PremierLeague
cp plans/nvidia.json /dev/null
python3 - <<'PY'
import json
p=json.load(open("plans/nvidia.json")); 
PY
echo ALLDONE >> batch2.log
