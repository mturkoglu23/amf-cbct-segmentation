"""
14_hata_analizi.py: Bir yöntemin kat 0 doğrulama tahminlerinde AMF hata türlerini çıkarır (yalnızca kat 0 doğrulama, 8 hasta).
- Her gerçek AMF bileşeni: boyut, MF'ye en kısa uzaklık, bulundu mu, vokselleri neye tahmin edildi (AMF/MF/arka plan).
- Her yanlış pozitif AMF bileşeni: boyut, gerçek MF'ye uzaklık, gerçek MF ile örtüşme.
Kullanım: python 14_hata_analizi.py <kod> <tahmin_klasoru>
"""
import os, sys, json
import numpy as np, SimpleITK as sitk, pandas as pd
from scipy import ndimage as ndi
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; RAW = r"D:\amf_deneyler\nnUNet_raw\Dataset501_AMF"
kod, pdir = sys.argv[1], sys.argv[2]
VAL = sorted(json.load(open(os.path.join(BASE, "bolme", "bolme.json"), encoding="utf-8"))["katlar"][0])
S = np.ones((3, 3, 3))
g_rows, f_rows = [], []
for p in VAL:
    gt = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "labelsTr", f"{p}.nii.gz")))
    pr = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(pdir, f"{p}.nii.gz")))
    dmf = ndi.distance_transform_edt(gt != 2); dmf_pred = ndi.distance_transform_edt(pr != 2) if (pr == 2).any() else np.full(gt.shape, np.inf)
    lg, ng = ndi.label(gt == 1, S); lp, npr = ndi.label(pr == 1, S)
    for i in range(1, ng + 1):
        m = lg == i
        g_rows.append(dict(hasta=p, boyut=int(m.sum()), mf_uzaklik=float(dmf[m].min()), mf_temas=bool(dmf[m].min() <= 1.0),
                           tahmin_mf_uzaklik=float(dmf_pred[m].min()), bulundu=bool((pr[m] == 1).any()),
                           oran_amf=float((pr[m] == 1).mean()), oran_mf=float((pr[m] == 2).mean()), oran_bg=float((pr[m] == 0).mean()),
                           taraf="A" if np.argwhere(m)[:, 0].mean() < gt.shape[0] / 2 else "B"))
    for j in range(1, npr + 1):
        m = lp == j
        if (gt[m] == 1).any(): continue
        f_rows.append(dict(hasta=p, boyut=int(m.sum()), gt_mf_uzaklik=float(dmf[m].min()), gt_mf_ortusme=float((gt[m] == 2).mean()),
                           tahmin_mf_uzaklik=float(dmf_pred[m].min())))
G, F = pd.DataFrame(g_rows), pd.DataFrame(f_rows)
os.makedirs(os.path.join(BASE, "analiz"), exist_ok=True)
G.to_csv(os.path.join(BASE, "analiz", f"{kod}_gt_bilesen.csv"), index=False); F.to_csv(os.path.join(BASE, "analiz", f"{kod}_yp_bilesen.csv"), index=False)
pd.set_option("display.width", 200)
print("== Gerçek AMF bileşenleri"); print(G.round(2).to_string(index=False))
print("\n== Yanlış pozitif AMF bileşenleri"); print(F.round(2).to_string(index=False))
print("\nÖzet: bulunan", G.bulundu.sum(), "/", len(G), "| bulunan boyut medyan", G[G.bulundu].boyut.median(), "| kaçan boyut medyan", G[~G.bulundu].boyut.median())
print("Kaçanlarda voksellerin ortalama MF olarak tahmin oranı", round(G[~G.bulundu].oran_mf.mean(), 3), "| arka plan", round(G[~G.bulundu].oran_bg.mean(), 3))
print("Tüm GT AMF vokselleri: AMF", round((G.boyut*G.oran_amf).sum()/G.boyut.sum(),3), "MF", round((G.boyut*G.oran_mf).sum()/G.boyut.sum(),3), "BG", round((G.boyut*G.oran_bg).sum()/G.boyut.sum(),3))
