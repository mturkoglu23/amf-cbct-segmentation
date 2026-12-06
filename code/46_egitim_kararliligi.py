"""46_egitim_kararliligi.py: Makale için eğitim kararlılığı tablosu (tüm nnU-Net koşuları, salt okuma).
Her koşu için training_log_*.txt dosyalarındaki 'Pseudo dice' satırlarından AMF kanalı alınır
(501: [AMF, MF] -> indeks 0; 505 bölge: [kompleks, AMF] -> indeks 1).
Çöküş tanımı (önceden kayıtlı gözlemlerle aynı anlam): son 25 epokta AMF sözde Dice ortalaması < 0,01.
Çıktı: sonuclar/makale/egitim_kararliligi.csv"""
import os, re, glob, ast
import pandas as pd
R = "D:/amf_deneyler/nnUNet_results"
KOS = {("Dataset501_AMF", "AMF_nnUNet__nnUNetPlans__3d_fullres"): ("M2", 0, False),
       ("Dataset501_AMF", "AMF_nnUNet__nnUNetPlans__2d"): ("M1", 0, False),
       ("Dataset501_AMF", "AMF_nnUNet__nnUNetResEncUNetMPlans__3d_fullres"): ("M8", 0, False),
       ("Dataset505_AMFFK", "AMF_nnUNet__nnUNetPlans__3d_fullres"): ("Network B (F1)", 1, False),
       ("Dataset501_AMF", "AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres"): ("Network A (F4)", 0, True),
       ("Dataset505_AMFFK", "AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres"): ("F5", 1, True)}
rows = []
for (ds, tr), (ad, idx, mil) in KOS.items():
    for fd in sorted(glob.glob(f"{R}/{ds}/{tr}/fold_*"), key=lambda s: int(s.split("_")[-1])):
        f = int(fd.split("_")[-1]); vals = {}
        for lg in sorted(glob.glob(f"{fd}/training_log_*.txt")):
            ep = None
            for line in open(lg, encoding="utf-8", errors="ignore"):
                m = re.search(r"Epoch (\d+)", line)
                if m: ep = int(m.group(1))
                m = re.search(r"Pseudo dice (\[.*\])", line)
                if m and ep is not None:
                    v = [float(x) for x in re.findall(r"float32\(([^)]+)\)", m.group(1))]
                    vals[ep] = v[idx]
        if not vals: continue
        eps = sorted(vals); son = [vals[e] for e in eps[-25:]]
        rows.append(dict(model=ad, mil=mil, fold=f, rol="outer" if f <= 4 else "inner", epok_son=eps[-1] + 1,
                         amf_max=max(vals.values()), amf_son25_ort=sum(son) / len(son),
                         tamam=os.path.exists(f"{fd}/checkpoint_final.pth"), cokme=sum(son) / len(son) < 0.01))
d = pd.DataFrame(rows); d.to_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sonuclar", "makale", "egitim_kararliligi.csv"), index=False)
pd.set_option("display.width", 200); print(d.round(3).to_string(index=False))
print(d[d.tamam].groupby(["model", "mil"]).agg(kosu=("cokme", "size"), cokme=("cokme", "sum")))
