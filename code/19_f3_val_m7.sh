#!/bin/bash
# F3 doğrulamasını temiz süreçte yeniden yapar, değerlendirir, ardından M7'yi (18) başlatır.
cd /c/Users/user/Desktop/amf_project/deneyler
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=16
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe; S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
log "GPU bekleniyor: başka bir proje GPU'yu kullanıyor (kullanılan bellek < 3 GB olunca başlar)"
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -gt 3000 ]; do sleep 120; done
log "F3 DOĞRULAMA (--val) başladı"
$S/nnUNetv2_train.exe 501 3d_fullres 0 -tr AMF_nnUNet_MIL --val >> loglar/F3_kat0_val.log 2>&1; log "F3 DOĞRULAMA rc=$?"
(cd kod; $PY 16_kapili_degerlendir.py F3 'D:\amf_deneyler\nnUNet_results\Dataset501_AMF\AMF_nnUNet_MIL__nnUNetPlans__3d_fullres\fold_0\validation' >> ../loglar/aday_F3_degerlendirme.log 2>&1); log "ADAY: F3 değerlendirme rc=$?"
log "ADAY BİTTİ"
$PY kod/18_resencl_calistir.py 0
