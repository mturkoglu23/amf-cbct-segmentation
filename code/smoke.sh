#!/bin/bash
# Kısa deneme eğitimleri: sh kod/smoke.sh <dataset> <config> <trainer...>
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=12
S=/c/Users/user/anaconda3/envs/amf_seg/Scripts; d=$1; c=$2; shift 2
for t in "$@"; do
  t0=$SECONDS; L=loglar/smoke_${t}_${d}_${c}${PLANS:+_$PLANS}.log
  $S/nnUNetv2_train.exe $d $c 0 -tr $t ${PLANS:+-p $PLANS} > $L 2>&1; rc=$?; t1=$SECONDS
  echo "SONUC $t $d $c rc=$rc $(grep -E 'Epoch time' $L | tail -1 | tr -d '\r') $(grep -E 'Mean Validation Dice' $L | tr -d '\r') $(grep -c Traceback $L) traceback sure_sn=$((t1-t0))"
done
