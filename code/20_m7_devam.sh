#!/bin/bash
# 20_m7_devam.sh: M7 (ResEnc-L, kat 0) yeniden başlatma. Kısa deneme 16.11'de geçti (rc=0), tekrarlanmaz.
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
VAL='D:\amf_deneyler\nnUNet_results\Dataset501_AMF\AMF_nnUNet__nnUNetResEncUNetLPlans__3d_fullres\fold_0\validation'
export nnUNet_n_proc_DA=16 PYTHONIOENCODING=utf-8
log "M7 YENİDEN BAŞLATILDI (kullanıcı: devam et); yarım klasör arsiv_hatali/M7_fold0_kullanici_durdurdu_20261116"
$PY kod/06_egitim_kuyrugu.py --yontemler M7 --katlar 0
(cd kod && $PY 16_kapili_degerlendir.py M7 "$VAL") >> loglar/M7_degerlendirme.log 2>&1
log "M7: değerlendirme rc=$?"; log "M7 BİTTİ"
