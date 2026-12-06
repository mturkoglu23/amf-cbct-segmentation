"""
08_durum.py: eğitim kuyruğunun anlık durumu. Kullanım: python kod\\08_durum.py
Her yöntem × kat için: tamamlandı / sürüyor (epok x/250, son epok süresi) / bekliyor.
"""
import os, glob, re, json

RES = r"D:\amf_deneyler\nnUNet_results"
Y = {"M1": ("Dataset501_AMF", "AMF_nnUNet__nnUNetPlans__2d", "nnU-Net 2B"),
     "M2": ("Dataset501_AMF", "AMF_nnUNet__nnUNetPlans__3d_fullres", "nnU-Net 3B"),
     "M3": ("Dataset501_AMF", "AMF_SMPUNet__nnUNetPlans__2d", "ResNet34 U-Net 2B"),
     "M4": ("Dataset502_AMF25D", "AMF_SMPUNet__nnUNetPlans__2d", "ResNet34 U-Net 2.5B"),
     "M5": ("Dataset501_AMF", "AMF_MedNeXt__nnUNetPlans__3d_fullres", "MedNeXt 3B"),
     "M6": ("Dataset501_AMF", "AMF_SwinUNETR__nnUNetPlans__3d_fullres", "SwinUNETR 3B"),
     "M3E": ("Dataset501_AMF", "AMF_SMPUNet_YalnizEtiketli__nnUNetPlans__2d", "E1: M3 yalnız etiketli")}
for m, (d, t, ad) in Y.items():
    cells = []
    for k in range(5):
        f = os.path.join(RES, d, t, f"fold_{k}")
        if os.path.exists(os.path.join(f, "validation", "summary.json")):
            s = json.load(open(os.path.join(f, "validation", "summary.json")))
            dice = s["mean"]
            cells.append(f"k{k}: TAMAM (AMF {dice['1']['Dice']:.2f}, MF {dice['2']['Dice']:.2f})")
        elif glob.glob(os.path.join(f, "training_log*.txt")):
            txt = open(sorted(glob.glob(os.path.join(f, "training_log*.txt")))[-1], encoding="utf-8", errors="ignore").read()
            ep = re.findall(r"Epoch (\d+)\s", txt); tm = re.findall(r"Epoch time: ([\d.]+) s", txt)
            pr = "tahmin" if "predicting" in txt else f"epok {int(ep[-1]) if ep else 0}/250"
            cells.append(f"k{k}: SÜRÜYOR ({pr}, {float(tm[-1]):.0f} sn/epok)" if tm else f"k{k}: başladı")
        else:
            cells.append(f"k{k}: bekliyor")
    print(f"{m} {ad:22s} | " + " | ".join(cells))
print("\nNot: summary.json'daki Dice, nnU-Net'in kendi (kat ortalaması, hasta başına) değeridir; resmi tablo kod/05 ve kod/07 ile üretilir.")
