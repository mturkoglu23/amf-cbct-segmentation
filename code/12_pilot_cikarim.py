"""
12_pilot_cikarim.py: Pilot kolunun (P0 veya P1) ROI modeliyle kat 0 doğrulama ROI'lerini tahmin eder,
tahminleri tam hacme geri yerleştirir ve değerlendirir.
Birleştirme: MF = M2 (1. aşama) tahmini; AMF = yalnızca 2. aşama ROI tahmini (M2'nin AMF'si atılır).
Kullanım: python 12_pilot_cikarim.py P0|P1
"""
import os, sys, json, subprocess
import numpy as np, SimpleITK as sitk

KOL = sys.argv[1]
DS = {"P0": ("503", "Dataset503_AMFROI"), "P1": ("504", "Dataset504_AMFROIMF")}[KOL]
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; PIL = r"D:\amf_deneyler\pilot"
RAW = r"D:\amf_deneyler\nnUNet_raw"; M2 = r"D:\amf_deneyler\nnUNet_results\Dataset501_AMF\AMF_nnUNet__nnUNetPlans__3d_fullres\fold_0\validation"
PY = r"C:\Users\user\anaconda3\envs\amf_seg\python.exe"; SC = r"C:\Users\user\anaconda3\envs\amf_seg\Scripts"
ENV = os.environ.copy(); ENV.update({"nnUNet_raw": RAW, "nnUNet_preprocessed": r"D:\amf_deneyler\nnUNet_preprocessed",
                                     "nnUNet_results": r"D:\amf_deneyler\nnUNet_results", "PYTHONIOENCODING": "utf-8"})
R = 48
roi_out = os.path.join(PIL, f"{KOL}_roi_tahmin"); vol_out = os.path.join(PIL, KOL)
os.makedirs(roi_out, exist_ok=True); os.makedirs(vol_out, exist_ok=True)

subprocess.check_call([os.path.join(SC, "nnUNetv2_predict.exe"), "-i", os.path.join(RAW, DS[1], "imagesTs"), "-o", roi_out,
                       "-d", DS[0], "-c", "3d_fullres", "-tr", "AMF_nnUNet", "-f", "0", "-chk", "checkpoint_final.pth"], env=ENV)

meta = json.load(open(os.path.join(PIL, "roi_meta.json")))
hastalar = sorted({v["hasta"] for v in meta.values() if v["kume"] == "dogrulama"})
for p in hastalar:
    pim = sitk.ReadImage(os.path.join(M2, f"{p}.nii.gz")); pred = sitk.GetArrayFromImage(pim)
    out = pred.copy(); out[out == 1] = 0
    for t in ("A", "B"):
        m = meta.get(f"{p}_{t}")
        if not m or not m["lo"]: continue
        r = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(roi_out, f"{p}_{t}.nii.gz")))
        lo = m["lo"]
        src = tuple(slice(max(l, 0), min(l + 2 * R, s)) for l, s in zip(lo, out.shape))
        dst = tuple(slice(s.start - l, s.stop - l) for s, l in zip(src, lo))
        reg = out[src]; reg[r[dst] == 1] = 1; out[src] = reg
    o = sitk.GetImageFromArray(out.astype(np.uint8)); o.CopyInformation(pim)
    sitk.WriteImage(o, os.path.join(vol_out, f"{p}.nii.gz"), useCompression=True)
print("birleştirildi:", len(hastalar))
subprocess.check_call([PY, os.path.join(BASE, "kod", "05_degerlendir.py"), f"{KOL}_kat0", vol_out], env=ENV,
                      cwd=os.path.join(BASE, "kod"))
