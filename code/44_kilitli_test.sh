#!/bin/bash
# 44_kilitli_test.sh: KİLİTLİ TEST tahminleri (PROTOKOL 2026-12-05 ön kaydı). 5 dış kat topluluğu. Yeniden başlatılabilir (biten model atlanır).
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe; S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=16
I='D:/amf_deneyler/nnUNet_raw/Dataset501_AMF/imagesTs'; K=/d/amf_deneyler/kilitli_test
mkdir -p $K/raw/Dataset501_AMF/imagesTr $K/raw/Dataset501_AMF/labelsTr
cp -n /d/amf_deneyler/nnUNet_raw/Dataset501_AMF/imagesTs/*.nii.gz $K/raw/Dataset501_AMF/imagesTr/
cp -n /d/amf_deneyler/nnUNet_raw/Dataset501_AMF/labelsTs/*.nii.gz $K/raw/Dataset501_AMF/labelsTr/
log "KİLİTLİ TEST: tahminler başladı"
# ad | dataset | yapılandırma | trainer | plans | olasılık
while read ad d c t p o; do
  out=$K/tahmin/$ad; n=$(ls $out/hasta_*.nii.gz 2>/dev/null | wc -l)
  if [ "$n" -ge 10 ]; then log "KİLİTLİ TEST: $ad zaten var"; continue; fi
  ek=""; [ "$o" = 1 ] && ek="--save_probabilities"
  $S/nnUNetv2_predict.exe -i "$I" -o "D:/amf_deneyler/kilitli_test/tahmin/$ad" -d $d -c $c -tr $t -p $p -f 0 1 2 3 4 -chk checkpoint_final.pth $ek < /dev/null > loglar/kilitli_tahmin_$ad.log 2>&1
  log "KİLİTLİ TEST: $ad tahmin rc=$?"
done <<'LISTE'
F4 501 3d_fullres AMF_nnUNet_MIL005 nnUNetPlans 1
F1 505 3d_fullres AMF_nnUNet nnUNetPlans 1
F5 505 3d_fullres AMF_nnUNet_MIL005 nnUNetPlans 1
M2 501 3d_fullres AMF_nnUNet nnUNetPlans 0
M1 501 2d AMF_nnUNet nnUNetPlans 0
M8 501 3d_fullres AMF_nnUNet nnUNetResEncUNetMPlans 0
LISTE
log "KİLİTLİ TEST: tahminler BİTTİ"
