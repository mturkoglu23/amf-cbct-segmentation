"""
07_sonuc_tablosu.py: yöntemlerin kat-dışı sonuçlarını özetler (PROTOKOL.md §5).
Girdi: sonuclar/<M>_hasta.csv, <M>_taraf.csv, loglar/sureler.csv, sonuclar/model_bilgisi.csv (varsa)
Çıktı: sonuclar/OZET_temel_yontemler.csv, sonuclar/karsilastirma_wilcoxon.csv, ekrana tablo
Not: Yalnızca 40 geliştirme hastası. Test kümesi kullanılmaz.
"""
import os, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = r"C:\Users\user\Desktop\amf_project\deneyler\sonuclar"
L = r"C:\Users\user\Desktop\amf_project\deneyler\loglar"
AD = {"M1": "nnU-Net 2B", "M2": "nnU-Net 3B", "M3": "U-Net ResNet34 (2B, ImageNet)", "M4": "U-Net ResNet34 (2.5B)",
      "M5": "MedNeXt (3B)", "M6": "SwinUNETR (3B)"}
rng = np.random.default_rng(0)


def ci(x, B=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return np.nan, np.nan
    bs = rng.choice(x, (B, len(x))).mean(1); return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


rows, per = [], {}
for m in sorted(AD):
    f = os.path.join(R, f"{m}_hasta.csv")
    if not os.path.exists(f): continue
    d = pd.read_csv(f); s = pd.read_csv(os.path.join(R, f"{m}_taraf.csv")); per[m] = d.set_index("hasta")
    lo, hi = ci(d.amf_dice)
    tp = (s.gt_amf & s.pred_amf).sum(); fn = (s.gt_amf & ~s.pred_amf).sum(); tn = (~s.gt_amf & ~s.pred_amf).sum(); fp = (~s.gt_amf & s.pred_amf).sum()
    rows.append({"kod": m, "yontem": AD[m], "n_hasta": len(d),
                 "AMF_Dice_ort": d.amf_dice.mean(), "AMF_Dice_SS": d.amf_dice.std(), "AMF_Dice_GA95": f"{lo:.3f}–{hi:.3f}",
                 "AMF_Dice_medyan": d.amf_dice.median(), "AMF_NSD": d.amf_nsd.mean(), "AMF_HD95_vox": d.amf_hd95.mean(),
                 "AMF_HD95_tanimsiz": int(d.amf_hd95.isna().sum()),
                 "MF_Dice_ort": d.mf_dice.mean(), "MF_Dice_SS": d.mf_dice.std(), "MF_NSD": d.mf_nsd.mean(), "MF_HD95_vox": d.mf_hd95.mean(),
                 "AMF_bilesen_duyarlilik": d.amf_bulunan_bilesen.sum() / d.amf_gt_bilesen.sum(),
                 "AMF_YP_bilesen_hasta": d.amf_yp_bilesen.mean(),
                 "taraf_duyarlilik": tp / (tp + fn), "taraf_ozgulluk": tn / (tn + fp) if tn + fp else np.nan})
T = pd.DataFrame(rows)
sf = os.path.join(L, "sureler.csv")
if os.path.exists(sf) and len(T):
    su = pd.read_csv(sf, header=None, names=["kod", "kat", "saat", "rc", "zaman"]).query("rc == 0").groupby("kod").saat.sum()
    T["egitim_saat_toplam"] = T.kod.map(su)
mf = os.path.join(R, "model_bilgisi.csv")
if os.path.exists(mf) and len(T): T = T.merge(pd.read_csv(mf), on="kod", how="left")
T.to_csv(os.path.join(R, "OZET_temel_yontemler.csv"), index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))

# eşleşmiş Wilcoxon (hasta başına AMF ve MF Dice), Holm düzeltmesi
W = []
ks = list(per)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        a, b = per[ks[i]], per[ks[j]]; h = a.index.intersection(b.index)
        for met in ("amf_dice", "mf_dice"):
            x, y = a.loc[h, met], b.loc[h, met]
            p = wilcoxon(x, y).pvalue if (x - y).abs().sum() > 0 else 1.0
            W.append({"A": ks[i], "B": ks[j], "olcut": met, "n": len(h), "fark_ort(A-B)": (x - y).mean(), "p": p})
W = pd.DataFrame(W)
if len(W):
    for met, g in W.groupby("olcut"):
        o = g.p.sort_values().index; m_ = len(o); adj = []
        run = 0
        for r, idx in enumerate(o):
            run = max(run, min(1.0, (m_ - r) * W.loc[idx, "p"])); W.loc[idx, "p_Holm"] = run
    W.to_csv(os.path.join(R, "karsilastirma_wilcoxon.csv"), index=False)
    print(W.round(4).to_string(index=False))
