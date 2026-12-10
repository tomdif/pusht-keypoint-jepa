#!/bin/bash
mkdir -p logs
# eval1.sh m s tag outtag ENV=...
m=$1; s=$2; tag=$3; ot=$4; shift 4
mm=${m#kp_}; ck=ckpts/${mm}_kp${tag}_s${s}.pt
env EVAL_N=100 TAG=${tag}${ot} LOAD=$ck "$@" python jepa_pusht.py $m 0 $s 2>&1 | grep --line-buffered -v -i warn > logs/${m}${tag}${ot}_s${s}.log
grep RESULT logs/${m}${tag}${ot}_s${s}.log
