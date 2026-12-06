"""
16_kapili_degerlendir.py: Bir yöntemin kat 0 doğrulama tahminlerini iki biçimde değerlendirir:
  1) ham: <kod>_kat0
  2) MF kapısı: <kod>K_kat0. Modelin KENDİ tahmin ettiği MF'nin her taraftaki merkezine 96^3 kutu (R=48) konur ve
     kutuların dışındaki AMF silinir (P-son ile aynı kural; R yalnızca eğitim hastalarından seçilmişti).
Kullanım: python 16_kapili_degerlendir.py <kod> <tahmin_klasoru>
"""
import os, sys, glob, subprocess
import numpy as np, SimpleITK as sitk
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; PY = r"C:\Users\user\anaconda3\envs\amf_seg\python.exe"
R = 48
kod, pdir = sys.argv[1], sys.argv[2]
out = os.path.join(r"D:\amf_deneyler\aday", f"{kod}K"); os.makedirs(out, exist_ok=True)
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
for k, d in ((f"{kod}_kat0", pdir), (f"{kod}K_kat0", out)):
    subprocess.check_call([PY, os.path.join(BASE, "kod", "05_degerlendir.py"), k, d], env=env, cwd=os.path.join(BASE, "kod"))
