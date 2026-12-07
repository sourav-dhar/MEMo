#!/bin/bash
cd /Users/sourav/Workspace/MEMo/research/last30days
export LAST30DAYS_NATIVE_SEARCH=1 LAST30DAYS_MEMORY_DIR="$PWD"
SK=/Users/sourav/.agents/skills/last30days
run() { # name topic extra...
  n=$1; t=$2; shift 2
  timeout 400 python3 $SK/scripts/last30days.py "$t" --plan plans/$n.json "$@" --emit=compact --save-dir="$PWD" --save-suffix=$n > $n-compact.md 2> $n-stderr.log
  echo "$n exit=$?" >> batch.log
}
: > batch.log
run nvidia "Nvidia Jensen Huang"
run cricket "Gautam Gambhir India cricket" --subreddits=Cricket,indiancricket
run epl "Premier League" --subreddits=soccer,PremierLeague
run ai "AI model release" --subreddits=LocalLLaMA,singularity
echo ALLDONE >> batch.log
