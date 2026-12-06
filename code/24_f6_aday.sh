#!/bin/bash
# 24_f6_aday.sh: F6 için sızıntısız aday üretimi.
#   1) F4'ü iç kat 5 (A'da eğitim, B'de tahmin) ve iç kat 6 (B'de eğitim, A'da tahmin) için eğitir.
#   2) İç modellerle ve kat 0 modeliyle olasılık haritalı tahmin üretir.
# Kaynak görüntüler yalnızca okunur; girdi kopyaları D:\amf_deneyler\aday\F6_girdi altına alınır.
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe
S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=16
log "F6 aday üretimi BAŞLADI (F4 iç kat 5 ve 6)"
$PY kod/06_egitim_kuyrugu.py --yontemler F4 --katlar 5,6
log "F6: iç eğitimler bitti rc=$?"
# Girdi alt kümeleri
$PY - <<'EOF'
import json, os, shutil
s = json.load(open(r'D:\amf_deneyler\nnUNet_preprocessed\Dataset501_AMF\splits_final.json'))
src = r'D:\amf_deneyler\nnUNet_raw\Dataset501_AMF\imagesTr'; base = r'D:\amf_deneyler\aday\F6_girdi'
for ad, liste in (('k5', s[5]['val']), ('k6', s[6]['val']), ('k0', s[0]['val'])):
    d = os.path.join(base, ad); os.makedirs(d, exist_ok=True)
    for h in liste: shutil.copy2(os.path.join(src, f'{h}_0000.nii.gz'), d)
EOF
for k in 5 6 0; do
  $S/nnUNetv2_predict.exe -i "D:\\amf_deneyler\\aday\\F6_girdi\\k$k" -o "D:\\amf_deneyler\\aday\\F6_olasilik\\k$k" -d 501 -c 3d_fullres -tr AMF_nnUNet_MIL005 -f $k -chk checkpoint_final.pth --save_probabilities > loglar/F6_tahmin_k$k.log 2>&1
  log "F6: kat $k olasılıklı tahmin rc=$?"
done
log "F6 aday üretimi BİTTİ"
