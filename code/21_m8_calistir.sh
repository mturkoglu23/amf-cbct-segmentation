#!/bin/bash
# 21_m8_calistir.sh: M8 (ResEnc-M, kat 0): kısa deneme (2 epok), eğitim, değerlendirme (ham + MF kapısı)
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
R='D:\amf_deneyler\nnUNet_results\Dataset501_AMF'
VAL="$R\AMF_nnUNet__nnUNetResEncUNetMPlans__3d_fullres\fold_0\validation"
export PYTHONIOENCODING=utf-8
out=$(PLANS=nnUNetResEncUNetMPlans bash kod/smoke.sh 501 3d_fullres SMOKE_AMF_nnUNet); log "M8 KISA DENEME: $out"
rm -rf "/d/amf_deneyler/nnUNet_results/Dataset501_AMF/SMOKE_AMF_nnUNet__nnUNetResEncUNetMPlans__3d_fullres"
echo "$out" | grep -q "rc=0" && echo "$out" | grep -q " 0 traceback" || { log "M8: kısa deneme başarısız, eğitim başlatılmadı"; exit 1; }
export nnUNet_n_proc_DA=16
$PY kod/06_egitim_kuyrugu.py --yontemler M8 --katlar 0
(cd kod && $PY 16_kapili_degerlendir.py M8 "$VAL") >> loglar/M8_degerlendirme.log 2>&1
log "M8: değerlendirme rc=$?"; log "M8 BİTTİ"
