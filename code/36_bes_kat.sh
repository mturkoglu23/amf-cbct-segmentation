#!/bin/bash
# 36_bes_kat.sh: 5 kat deneyleri (PROTOKOL 2026-11-27 ön kaydı). Yeniden başlatılabilir: tamamlanan adımlar atlanır.
#   Her dış kat k=1..4: F4, F1, M2 (kat k) + F4, F1 iç bölmeler -> olasılıklı tahmin -> M2 değerlendirme -> F13 hattı (35_f13_kat.py)
#   Ardından M1 ve M8 (katlar 1-4) + değerlendirme.
cd /c/Users/user/Desktop/amf_project/deneyler
PY=/c/Users/user/anaconda3/envs/amf_seg/python.exe; S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> loglar/kuyruk.log; }
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=16
RES='D:\amf_deneyler\nnUNet_results\Dataset501_AMF'
tahmin(){ # $1=model(F4|F1) $2=idx
  local o="D:/amf_deneyler/bes_kat/olasilik/$1/k$2" i="D:/amf_deneyler/bes_kat/girdi/k$2" n
  n=$(ls "/d/amf_deneyler/bes_kat/olasilik/$1/k$2/"*.npz 2>/dev/null | wc -l); [ "$n" -ge 8 ] && { log "5KAT: $1 k$2 tahmin zaten var, atlandı"; return; }
  if [ "$1" = F4 ]; then a="-d 501 -tr AMF_nnUNet_MIL005"; else a="-d 505 -tr AMF_nnUNet"; fi
  $S/nnUNetv2_predict.exe -i "$i" -o "$o" $a -c 3d_fullres -f $2 -chk checkpoint_final.pth --save_probabilities > loglar/5kat_tahmin_$1_k$2.log 2>&1
  log "5KAT: $1 k$2 olasılıklı tahmin rc=$?"
}
log "5KAT BAŞLADI"
for k in 1 2 3 4; do
  i=$((7 + 2 * (k - 1))); j=$((i + 1))
  $PY kod/06_egitim_kuyrugu.py --yontemler F4,F1,M2 --katlar $k
  $PY kod/06_egitim_kuyrugu.py --yontemler F4,F1 --katlar $i,$j
  $PY - $k $i $j <<'PYEOF'
import json, os, shutil, sys
s = json.load(open(r'D:\amf_deneyler\nnUNet_preprocessed\Dataset501_AMF\splits_final.json'))
src = r'D:\amf_deneyler\nnUNet_raw\Dataset501_AMF\imagesTr'
for x in map(int, sys.argv[1:]):
    d = os.path.join(r'D:\amf_deneyler\bes_kat\girdi', f'k{x}'); os.makedirs(d, exist_ok=True)
    for h in s[x]['val']:
        t = os.path.join(d, f'{h}_0000.nii.gz')
        if not os.path.exists(t): shutil.copy2(os.path.join(src, f'{h}_0000.nii.gz'), t)
PYEOF
  for m in F4 F1; do for x in $k $i $j; do tahmin $m $x; done; done
  [ -f sonuclar/M2K_kat$k\_hasta.csv ] || { (cd kod && $PY 37_kapili_kat.py M2 $k "$RES\AMF_nnUNet__nnUNetPlans__3d_fullres\fold_$k\validation") >> loglar/5kat_degerlendirme.log 2>&1; log "5KAT: M2 kat$k değerlendirme rc=$?"; }
  [ -f sonuclar/F13_kat$k\_hasta.csv ] || { (cd kod && $PY -u 35_f13_kat.py $k) > loglar/5kat_F13_kat$k.log 2>&1; log "5KAT: F13 kat$k hattı rc=$?"; }
  log "5KAT: dış kat $k BİTTİ"
done
$PY kod/06_egitim_kuyrugu.py --yontemler M1,M8 --katlar 1,2,3,4
for k in 1 2 3 4; do
  [ -f sonuclar/M1K_kat$k\_hasta.csv ] || { (cd kod && $PY 37_kapili_kat.py M1 $k "$RES\AMF_nnUNet__nnUNetPlans__2d\fold_$k\validation") >> loglar/5kat_degerlendirme.log 2>&1; log "5KAT: M1 kat$k değerlendirme rc=$?"; }
  [ -f sonuclar/M8K_kat$k\_hasta.csv ] || { (cd kod && $PY 37_kapili_kat.py M8 $k "$RES\AMF_nnUNet__nnUNetResEncUNetMPlans__3d_fullres\fold_$k\validation") >> loglar/5kat_degerlendirme.log 2>&1; log "5KAT: M8 kat$k değerlendirme rc=$?"; }
done
log "5KAT BİTTİ"
