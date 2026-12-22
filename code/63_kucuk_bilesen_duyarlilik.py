# -*- coding: utf-8 -*-
"""63 - Post hoc duyarlilik: <10 vokselli referans (GT) bilesenleri cikarildiginda bilesen F1.
Yalnizca mevcut bilesen tablolari okunur (D_maske_gt_bilesen.csv, D_maske_tahmin_bilesen.csv);
maskeler/klasorler degistirilmez. F1 = 2D / (G + D + FP).
Kural: G'den ve D'den <10 voksel GT bilesenleri dusulur. Yalnizca boyle bir bilesenle ortusen
tahmin bilesenleri ne TP ne FP sayilir; tespit edilmis kucuk GT yoksa bu sayi 0'dir (kontrol edilir).
"""
import os
import pandas as pd

KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sonuclar", "makale")
GT = pd.read_csv(os.path.join(KOK, "hakem_ek", "D_maske_gt_bilesen.csv"))
PR = pd.read_csv(os.path.join(KOK, "hakem_ek", "D_maske_tahmin_bilesen.csv"))
ESIK = 10
YONTEMLER = ["F13", "M2", "M2-G"]

def f1(G, D, FP):
    return 2 * D / (G + D + FP) if (G + D + FP) else float("nan")

satirlar = []
for kume in ["CV", "Test"]:
    for y in YONTEMLER:
        g = GT[(GT.kume == kume) & (GT.yontem == y)]
        p = PR[(PR.kume == kume) & (PR.yontem == y)]
        G0, D0 = len(g), int(g.bulundu.sum())
        FP = int((~p.ortusur.astype(bool)).sum())
        kucuk = g[g.hacim < ESIK]
        kucuk_bulunan = int(kucuk.bulundu.sum())
        # Tespit edilmis kucuk GT varsa, yalniz ona ortusen tahminler bu tablodan ayirt edilemez.
        assert kucuk_bulunan == 0, f"{kume} {y}: tespit edilmis kucuk GT var; tahmin-GT eslesmesi gerekir"
        G1, D1 = G0 - len(kucuk), D0 - kucuk_bulunan
        satirlar.append(dict(kume=kume, yontem=y, G=G0, D=D0, FP=FP, F1=round(f1(G0, D0, FP), 3),
                             n_kucuk_gt=len(kucuk), kucuk_gt_bulunan=kucuk_bulunan,
                             yalniz_kucuge_ortusen_tahmin=0,
                             G_haric=G1, D_haric=D1, FP_haric=FP, F1_haric=round(f1(G1, D1, FP), 3),
                             F1_haric_kesir=f"{2*D1}/{G1+D1+FP}"))
df = pd.DataFrame(satirlar)
cikti = os.path.join(KOK, "hakem4")
os.makedirs(cikti, exist_ok=True)
df.to_csv(os.path.join(cikti, "kucuk_bilesen_duyarlilik.csv"), index=False)
print(df.to_string(index=False))
