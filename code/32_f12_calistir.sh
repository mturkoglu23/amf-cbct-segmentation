#!/bin/bash
# 32_f12_calistir.sh: F12 için F1'i iç kat 5 ve 6'da eğitir, iç yarılara olasılıklı tahmin üretir, hakemi çalıştırır.
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe; S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=16
log "F12: F1 iç kat 5/6 eğitimi BAŞLADI"
$PY kod/06_egitim_kuyrugu.py --yontemler F1 --katlar 5,6
log "F12: iç eğitimler bitti rc=$?"
for k in 5 6; do
  $S/nnUNetv2_predict.exe -i "D:\\amf_deneyler\\aday\\F6_girdi\\k$k" -o "D:\\amf_deneyler\\aday\\F12_F1olasilik\\k$k" -d 505 -c 3d_fullres -tr AMF_nnUNet -f $k -chk checkpoint_final.pth --save_probabilities > loglar/F12_tahmin_k$k.log 2>&1
  log "F12: F1 kat $k olasılıklı tahmin rc=$?"
done
(cd kod && $PY -u 33_f12_hakem.py) > loglar/F12_hakem.log 2>&1; log "F12: hakem rc=$?"; log "F12 BİTTİ"
grep -a "İç küme\|OOF\|DURMA\|kat0:\|duyarl\|Taraf" loglar/F12_hakem.log
