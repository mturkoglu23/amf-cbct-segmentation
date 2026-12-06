#!/bin/bash
# 22_f4_calistir.sh: F4 (MIL 0,05, kat 0): kısa deneme, eğitim, değerlendirme (ham + MF kapısı)
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
VAL='D:\amf_deneyler\nnUNet_results\Dataset501_AMF\AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres\fold_0\validation'
export PYTHONIOENCODING=utf-8
out=$(bash kod/smoke.sh 501 3d_fullres SMOKE_AMF_nnUNet_MIL005); log "F4 KISA DENEME: $out"
rm -rf "/d/amf_deneyler/nnUNet_results/Dataset501_AMF/SMOKE_AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres"
echo "$out" | grep -q "rc=0" && echo "$out" | grep -q " 0 traceback" || { log "F4: kısa deneme başarısız, eğitim başlatılmadı"; exit 1; }
export nnUNet_n_proc_DA=16
$PY kod/06_egitim_kuyrugu.py --yontemler F4 --katlar 0
(cd kod && $PY 16_kapili_degerlendir.py F4 "$VAL") >> loglar/F4_degerlendirme.log 2>&1
log "F4: değerlendirme rc=$?"; log "F4 BİTTİ"
