"""31_f11_topluluk.py: F11 = ort(F1, F4, F10) olasılıkları + MF kapısı (PROTOKOL 2026-11-26 ön kaydı). Eğitim/ayar yok."""
import os, glob, subprocess, sys, json
import numpy as np, SimpleITK as sitk
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"
F4 = r"D:\amf_deneyler\aday\F6_olasilik\k0"; F1 = r"D:\amf_deneyler\aday\F8_F1olasilik"; OUT = r"D:\amf_deneyler\aday\F11"; F10 = r"D:\amf_deneyler\aday\F10_olasilik"; R = 48
os.makedirs(OUT, exist_ok=True)
lab = json.load(open(r"D:\amf_deneyler\nnUNet_raw\Dataset505_AMFFK\dataset.json"))["labels"]; print("505 etiketleri:", lab)
for f in sorted(glob.glob(os.path.join(F4, "hasta_*.nii.gz"))):
    h = os.path.basename(f)[:-7]; im = sitk.ReadImage(f)
    p4 = np.load(os.path.join(F4, f"{h}.npz"))["probabilities"].astype(np.float16)
    p1 = np.load(os.path.join(F1, f"{h}.npz"))["probabilities"].astype(np.float16)
    if h == "hasta_006": print("kontrol: F1 kanal0 ort", float(p1[0].mean()), "kanal1 ort", float(p1[1].mean()), "(kompleks ≥ amf beklenir)")
    p10 = np.load(os.path.join(F10, f"{h}.npz"))["probabilities"].astype(np.float16)
    pk = (p4[1] + p4[2] + p1[0] + p10[1] + p10[2]) / 3; pa = (p4[1] + p1[1] + p10[1]) / 3; del p4, p1, p10
    a = np.zeros(pk.shape, np.uint8); a[pk >= 0.5] = 2; a[(pk >= 0.5) & (pa >= 0.5)] = 1; del pk, pa
    keep = np.zeros(a.shape, bool); n = a.shape[0]
    for lo, hi in ((0, n // 2), (n // 2, n)):
        mf = np.zeros(a.shape, bool); mf[lo:hi] = a[lo:hi] == 2
        if not mf.any(): continue
        c = np.argwhere(mf).mean(0)
        keep[tuple(slice(max(int(round(ci)) - R, 0), min(int(round(ci)) + R, s)) for ci, s in zip(c, a.shape))] = True
    a[(a == 1) & ~keep] = 0
    o = sitk.GetImageFromArray(a); o.CopyInformation(im); sitk.WriteImage(o, os.path.join(OUT, f"{h}.nii.gz"), useCompression=True); print(h, "tamam", flush=True)
subprocess.check_call([sys.executable, os.path.join(BASE, "kod", "05_degerlendir.py"), "F11_kat0", OUT],
                      env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=os.path.join(BASE, "kod"))
