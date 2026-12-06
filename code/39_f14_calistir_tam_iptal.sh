#!/bin/bash
# 39_f14_calistir.sh: F14 (PROTOKOL 2026-12-01 ön kaydı). 36_bes_kat.sh bitince başlar. Yeniden başlatılabilir.
#   Her kat k=0..4: F5 dış + iç eğitimler -> F5 olasılıklı tahmin (k, iç×2) -> 38_f14_kat.py k
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe; S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=16
log "F14: 5 kat kuyruğunun bitmesi bekleniyor"
until grep -aq "5KAT BİTTİ" loglar/kuyruk.log; do sleep 120; done
log "F14 BAŞLADI"
for k in 0 1 2 3 4; do
  if [ $k = 0 ]; then i=5; j=6; else i=$((7 + 2 * (k - 1))); j=$((i + 1)); fi
  $PY kod/06_egitim_kuyrugu.py --yontemler F5 --katlar $k,$i,$j
  $PY - $k $i $j <<'PYEOF'
import json, os, shutil, sys
s = json.load(open(os.path.join("D:" + os.sep, "amf_deneyler", "nnUNet_preprocessed", "Dataset501_AMF", "splits_final.json")))
src = os.path.join("D:" + os.sep, "amf_deneyler", "nnUNet_raw", "Dataset501_AMF", "imagesTr")
for x in map(int, sys.argv[1:]):
    d = os.path.join("D:" + os.sep, "amf_deneyler", "bes_kat", "girdi", f"k{x}"); os.makedirs(d, exist_ok=True)
    for h in s[x]["val"]:
        t = os.path.join(d, f"{h}_0000.nii.gz")
        if not os.path.exists(t): shutil.copy2(os.path.join(src, f"{h}_0000.nii.gz"), t)
PYEOF
  for x in $k $i $j; do
    n=$(ls /d/amf_deneyler/bes_kat/olasilik/F5/k$x/*.npz 2>/dev/null | wc -l)
    if [ "$n" -ge 8 ]; then log "F14: F5 k$x tahmin zaten var, atlandı"; continue; fi
    $S/nnUNetv2_predict.exe -i "D:/amf_deneyler/bes_kat/girdi/k$x" -o "D:/amf_deneyler/bes_kat/olasilik/F5/k$x" -d 505 -tr AMF_nnUNet_MIL005 -c 3d_fullres -f $x -chk checkpoint_final.pth --save_probabilities > loglar/f14_tahmin_F5_k$x.log 2>&1
    log "F14: F5 k$x olasılıklı tahmin rc=$?"
  done
  [ -f sonuclar/F14_kat$k\_hasta.csv ] || { (cd kod && $PY -u 38_f14_kat.py $k) > loglar/f14_kat$k.log 2>&1; log "F14: kat$k hattı rc=$?"; }
done
log "F14 BİTTİ"
