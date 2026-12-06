"""48_kacirilan_boyut.py: F13 ve M2 için bulunan/kaçırılan GT AMF bileşenlerinin hacmi (salt okuma). Çıktı: sonuclar/makale/kacirilan_boyut.csv"""
import glob, os, numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
S = np.ones((3, 3, 3), bool); D = "D:/amf_deneyler"
rd = lambda f: sitk.GetArrayFromImage(sitk.ReadImage(f))
def kaynak(model, kume):
    if kume == "CV":
        out = []
        for k in range(5):
            if model == "F13": d = f"{D}/bes_kat/F13R/k0" if k == 0 else f"{D}/bes_kat/F13/k{k}"
            else: d = None
            out += [(f, f"{D}/nnUNet_raw/Dataset501_AMF/labelsTr/{os.path.basename(f)}") for f in sorted(glob.glob(d + "/*.nii.gz"))] if d else []
        return out
    return [(f, f"{D}/kilitli_test/raw/Dataset501_AMF/labelsTr/{os.path.basename(f)}") for f in sorted(glob.glob(f"{D}/kilitli_test/{model}/*.nii.gz"))]
rows = []
for model, kume in (("F13", "CV"), ("F13", "test")):
    for pf, gf in kaynak(model, kume):
        g = rd(gf) == 1; p = rd(pf) == 1; lg, n = ndi.label(g, S)
        for i in range(1, n + 1):
            c = lg == i; rows.append(dict(model=model, kume=kume, hasta=os.path.basename(gf)[:-7], hacim=int(c.sum()), bulundu=bool((c & p).any())))
d = pd.DataFrame(rows); d.to_csv("sonuclar/makale/kacirilan_boyut.csv", index=False)
for (m, k), x in d.groupby(["model", "kume"]):
    b, y = x[x.bulundu].hacim, x[~x.bulundu].hacim
    print(m, k, "n", len(x), "bulunan", len(b), "medyan", b.median(), "IQR", b.quantile([.25, .75]).tolist(), "| kaçan", len(y), "medyan", y.median(), "IQR", y.quantile([.25, .75]).tolist(),
          "| <=50 vox bulunma", int(x[x.hacim <= 50].bulundu.sum()), "/", int((x.hacim <= 50).sum()), "| >50", int(x[x.hacim > 50].bulundu.sum()), "/", int((x.hacim > 50).sum()))
