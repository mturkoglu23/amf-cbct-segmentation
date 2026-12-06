"""
15_aday_veri.py: F1/F2 (bölge tabanlı "foramen kompleksi") için Dataset505_AMFFK'yi hazırlar.
Görüntüler, etiketler, ön işleme ve bölme Dataset501 ile birebir aynıdır; yalnızca dataset.json bölge tanımı içerir:
  bölge 0 "kompleks" = MF ∪ AMF (etiket 1 ve 2), bölge 1 "amf" = AMF (etiket 1).
  Dışa aktarım: kompleks -> 2 (MF), ardından amf -> 1 (AMF) üzerine yazılır.
Ön işlenmiş 501 klasörü kopyalanır (yeniden ön işleme yok; aynı veri). Kaynak veriye dokunulmaz.
"""
import os, json, shutil
PRE = r"D:\amf_deneyler\nnUNet_preprocessed"; RAW = r"D:\amf_deneyler\nnUNet_raw"
src, dst = os.path.join(PRE, "Dataset501_AMF"), os.path.join(PRE, "Dataset505_AMFFK")
os.makedirs(dst, exist_ok=True)
for f in ("nnUNetPlans_3d_fullres", "gt_segmentations"):
    if not os.path.isdir(os.path.join(dst, f)): shutil.copytree(os.path.join(src, f), os.path.join(dst, f))
for f in ("splits_final.json", "dataset_fingerprint.json"): shutil.copy(os.path.join(src, f), os.path.join(dst, f))
pl = json.load(open(os.path.join(src, "nnUNetPlans.json")))
pl["dataset_name"] = "Dataset505_AMFFK"; pl["configurations"] = {"3d_fullres": pl["configurations"]["3d_fullres"]}
json.dump(pl, open(os.path.join(dst, "nnUNetPlans.json"), "w"), indent=1)
dj = json.load(open(os.path.join(src, "dataset.json")))
dj["labels"] = {"background": 0, "kompleks": [1, 2], "amf": [1]}; dj["regions_class_order"] = [2, 1]
dj["description"] = "F serisi: Dataset501 ile aynı veri; bölge tabanlı foramen kompleksi (MF∪AMF) + AMF"
json.dump(dj, open(os.path.join(dst, "dataset.json"), "w"), indent=1)
os.makedirs(os.path.join(RAW, "Dataset505_AMFFK"), exist_ok=True)
json.dump(dj, open(os.path.join(RAW, "Dataset505_AMFFK", "dataset.json"), "w"), indent=1)
print("hazır:", dst, "| vaka:", len([x for x in os.listdir(os.path.join(dst, "nnUNetPlans_3d_fullres")) if x.endswith(".pkl")]))
