#!/bin/bash
# 23_f5_calistir.sh: F5 (505 bölge tabanlı + MIL 0,05, kat 0): kısa deneme, eğitim, değerlendirme (ham + MF kapısı)
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
VAL='D:\amf_deneyler\nnUNet_results\Dataset505_AMFFK\AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres\fold_0\validation'
export PYTHONIOENCODING=utf-8
out=$(bash kod/smoke.sh 505 3d_fullres SMOKE_AMF_nnUNet_MIL005); log "F5 KISA DENEME: $out"
rm -rf "/d/amf_deneyler/nnUNet_results/Dataset505_AMFFK/SMOKE_AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres"
echo "$out" | grep -q "rc=0" && echo "$out" | grep -q " 0 traceback" || { log "F5: kısa deneme başarısız, eğitim başlatılmadı"; exit 1; }
export nnUNet_n_proc_DA=16
$PY kod/06_egitim_kuyrugu.py --yontemler F5 --katlar 0
(cd kod && $PY 16_kapili_degerlendir.py F5 "$VAL") >> loglar/F5_degerlendirme.log 2>&1
log "F5: değerlendirme rc=$?"; log "F5 BİTTİ"
