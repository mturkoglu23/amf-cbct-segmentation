#!/bin/bash
# 30_f10_calistir.sh: F10 (F4 + AMF odaklı örnekleme, kat 0): kısa deneme, eğitim, F10/F10K değerlendirme, olasılıklı tahmin, F10T topluluğu
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe; S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8
VAL='D:\amf_deneyler\nnUNet_results\Dataset501_AMF\AMF_nnUNet_MIL005_AMFOdak__nnUNetPlans__3d_fullres\fold_0\validation'
out=$(bash kod/smoke.sh 501 3d_fullres SMOKE_AMF_nnUNet_MIL005_AMFOdak); log "F10 KISA DENEME: $out"
rm -rf "/d/amf_deneyler/nnUNet_results/Dataset501_AMF/SMOKE_AMF_nnUNet_MIL005_AMFOdak__nnUNetPlans__3d_fullres"
echo "$out" | grep -q "rc=0" && echo "$out" | grep -q " 0 traceback" || { log "F10: kısa deneme başarısız, eğitim başlatılmadı"; exit 1; }
export nnUNet_n_proc_DA=16
$PY kod/06_egitim_kuyrugu.py --yontemler F10 --katlar 0
(cd kod && $PY 16_kapili_degerlendir.py F10 "$VAL") >> loglar/F10_degerlendirme.log 2>&1; log "F10: değerlendirme rc=$?"
$S/nnUNetv2_predict.exe -i 'D:\amf_deneyler\aday\F6_girdi\k0' -o 'D:\amf_deneyler\aday\F10_olasilik' -d 501 -c 3d_fullres -tr AMF_nnUNet_MIL005_AMFOdak -f 0 -chk checkpoint_final.pth --save_probabilities > loglar/F10_tahmin.log 2>&1
log "F10: olasılıklı tahmin rc=$?"
(cd kod && $PY -u 29_f10t_topluluk.py) > loglar/F10T_topluluk.log 2>&1; log "F10T: değerlendirme rc=$?"; log "F10 BİTTİ"
grep -a "kat0:\|duyarl\|Taraf" loglar/F10_degerlendirme.log loglar/F10T_topluluk.log
