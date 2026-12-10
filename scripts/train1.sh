#!/bin/bash
mkdir -p logs
m=$1; s=$2; tag=$3; shift 3
f=results/runs/${m}${tag}_s${s}.json; [ -f $f ] && exit 0
env EVAL_N=100 TAG=$tag "$@" python jepa_pusht.py $m $(for kv in "$@"; do case $kv in STEPS=*) echo ${kv#STEPS=};; esac; done | tail -1 | grep . || echo 15000) $s 2>&1 | grep --line-buffered -v -i warn > logs/${m}${tag}_s${s}.log
grep RESULT logs/${m}${tag}_s${s}.log
