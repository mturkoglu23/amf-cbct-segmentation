#!/bin/bash
# 57_duyarlilik_tahmin.sh: Kilitli test duyarlılık analizi tahminleri (PROTOKOL, hakem 2. tur MAJ-3). Çökmüş kat üyeleri dışlanır.
# M2-4: M2 kat 0,2,3,4 (etiket). F1_3kat: ağ B kat 0,1,2 (olasılıklı). Yeniden başlatılabilir.
cd /c/Users/user/Desktop/amf_project/deneyler
S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=8
I='D:/amf_deneyler/nnUNet_raw/Dataset501_AMF/imagesTs'; K=D:/amf_deneyler/kilitli_test/duyarlilik
log "DUYARLILIK: tahminler başladı"
while read ad d t katlar o; do
  n=$(ls /d/amf_deneyler/kilitli_test/duyarlilik/$ad/hasta_*.nii.gz 2>/dev/null | wc -l)
  if [ "$n" -ge 10 ]; then log "DUYARLILIK: $ad zaten var"; continue; fi
  ek=""; [ "$o" = 1 ] && ek="--save_probabilities"
  $S/nnUNetv2_predict.exe -i "$I" -o "$K/$ad" -d $d -c 3d_fullres -tr $t -p nnUNetPlans -f ${katlar//,/ } -chk checkpoint_final.pth $ek < /dev/null > loglar/duyarlilik_$ad.log 2>&1
  log "DUYARLILIK: $ad tahmin rc=$?"
done <<'LISTE'
M2_4kat 501 AMF_nnUNet 0,2,3,4 0
F1_3kat 505 AMF_nnUNet 0,1,2 1
LISTE
log "DUYARLILIK: tahminler BİTTİ"
