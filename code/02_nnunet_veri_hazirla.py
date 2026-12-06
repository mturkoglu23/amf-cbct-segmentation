"""
02_nnunet_veri_hazirla.py: sagittal kesit yığınlarını 3B hacim dosyalarına (NIfTI) çevirir.
Kaynak klasöre YAZMAZ; yalnızca okur. __MACOSX ve '._' dosyaları dışlanır.

Dizi ekseni: numpy (N, H, W). Eksen 0 = sagittal kesit indeksi (etiketlemenin yapıldığı düzlem).
Voksel aralığı bilinmediği için (1, 1, 1) varsayılır (izotropik varsayım; PROTOKOL.md'de kayıtlı).

Dataset501_AMF   : 1 kanal (2B, 3B nnU-Net, 2B önceden eğitilmiş U-Net, 3B MedNeXt/SwinUNETR)
Dataset502_AMF25D: 5 kanal = eksen 0 boyunca z-2 … z+2 kaydırılmış kopyalar (2.5B model; kenarda tekrar)
imagesTr: yalnızca 40 geliştirme hastası. imagesTs: 10 kilitli test hastası (yalnızca nihai değerlendirmede).
"""
import os, sys, json, re
from multiprocessing import Pool
import numpy as np
from PIL import Image
import SimpleITK as sitk

BASE = r"C:\Users\user\Desktop\amf_project"
SRC = os.path.join(BASE, r"yeni_patient_based\aksesuar_mf_v1635-patient-masks-20261109T181421\train")
RAW = os.environ.get("nnUNet_raw", r"D:\amf_deneyler\nnUNet_raw")
B = json.load(open(os.path.join(BASE, "deneyler", "bolme", "bolme.json"), encoding="utf-8"))
TEST = set(B["test_kilitli"])
D1, D2 = os.path.join(RAW, "Dataset501_AMF"), os.path.join(RAW, "Dataset502_AMF25D")
K = 2  # 2.5B komşu kesit sayısı (her yönde)


def stack(p, sub, ext):
    d = os.path.join(SRC, p, sub)
    fs = sorted((f for f in os.listdir(d) if f.endswith(ext) and not f.startswith("._")),
                key=lambda f: int(re.search(r"(\d+)", f).group(1)))
    return np.stack([np.asarray(Image.open(os.path.join(d, f))) for f in fs]).astype(np.uint8), fs


def save(arr, f):
    im = sitk.GetImageFromArray(arr); im.SetSpacing((1.0, 1.0, 1.0)); sitk.WriteImage(im, f, useCompression=True)


def one(p):
    img, fi = stack(p, "images", ".jpg"); msk, fm = stack(p, "masks", ".png")
    assert img.shape == msk.shape, p
    assert [os.path.splitext(a)[0] for a in fi] == [os.path.splitext(a)[0] for a in fm], p
    assert set(np.unique(msk)) <= {0, 1, 2}, p
    split = "Ts" if p in TEST else "Tr"
    save(img, os.path.join(D1, f"images{split}", f"{p}_0000.nii.gz"))
    pad = np.pad(img, ((K, K), (0, 0), (0, 0)), mode="edge")
    for c, s in enumerate(range(-K, K + 1)):
        save(pad[K + s:K + s + img.shape[0]], os.path.join(D2, f"images{split}", f"{p}_{c:04d}.nii.gz"))
    for D in (D1, D2):
        save(msk, os.path.join(D, f"labels{split}", f"{p}.nii.gz"))
    return p, img.shape, int((msk == 1).sum()), int((msk == 2).sum())


if __name__ == "__main__":
    for D in (D1, D2):
        for s in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"): os.makedirs(os.path.join(D, s), exist_ok=True)
    pts = sorted(B["gelistirme"] + B["test_kilitli"])
    with Pool(8) as pool:
        res = pool.map(one, pts)
    for r in res: print(*r)
    lab = {"background": 0, "amf": 1, "mental_foramen": 2}
    json.dump({"channel_names": {"0": "CBCT"}, "labels": lab, "numTraining": len(B["gelistirme"]), "file_ending": ".nii.gz",
               "description": "AMF/MF v1635, 1 kanal, izotropik varsayım (1,1,1)"}, open(os.path.join(D1, "dataset.json"), "w"), indent=1)
    json.dump({"channel_names": {str(c): f"CBCT_z{s:+d}" for c, s in enumerate(range(-K, K + 1))}, "labels": lab,
               "numTraining": len(B["gelistirme"]), "file_ending": ".nii.gz",
               "description": "AMF/MF v1635, 2.5B: 5 komşu sagittal kesit kanal olarak"}, open(os.path.join(D2, "dataset.json"), "w"), indent=1)
    print("tamam", len(res))
