"""37_kapili_kat.py: 16_kapili_degerlendir.py'nin kat parametreli hali. Kullanım: python 37_kapili_kat.py <kod> <kat> <tahmin_klasoru>
Çıktılar: <kod>_kat<k> (ham) ve <kod>K_kat<k> (modelin kendi MF'sine 96^3 kapı, R=48)."""
import os, sys, glob, subprocess
import numpy as np, SimpleITK as sitk
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; R = 48
kod, k, pdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
out = os.path.join("D:" + os.sep, "amf_deneyler", "bes_kat", f"{kod}K", f"k{k}"); os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(pdir, "hasta_*.nii.gz"))):
    im = sitk.ReadImage(f); a = sitk.GetArrayFromImage(im); keep = np.zeros(a.shape, bool); n = a.shape[0]
    for lo_, hi_ in ((0, n // 2), (n // 2, n)):
        mf = np.zeros(a.shape, bool); mf[lo_:hi_] = a[lo_:hi_] == 2
        if not mf.any(): continue
        c = np.argwhere(mf).mean(0)
        keep[tuple(slice(max(int(round(ci)) - R, 0), min(int(round(ci)) + R, s)) for ci, s in zip(c, a.shape))] = True
    b = a.copy(); b[(b == 1) & ~keep] = 0
    o = sitk.GetImageFromArray(b.astype(np.uint8)); o.CopyInformation(im); sitk.WriteImage(o, os.path.join(out, os.path.basename(f)), useCompression=True)
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
for nm, d in ((f"{kod}_kat{k}", pdir), (f"{kod}K_kat{k}", out)):
    subprocess.check_call([sys.executable, os.path.join(BASE, "kod", "05_degerlendir.py"), nm, d], env=env, cwd=os.path.join(BASE, "kod"))
