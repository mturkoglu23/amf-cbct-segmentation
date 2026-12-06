"""59_hakem3_ek_analizler.py: 3. hakem turu (AI hakem) ek analizleri; yeni çıkarım yok, mevcut bileşen eşleştirme tabloları kullanılır.
- Bire bir eşleştirmeli bileşen F1: tahmin bileşenlerinin hiçbiri birden fazla GT ile örtüşmediğinden (denetlenir) en büyük bire bir
  eşleşme = bulunan GT sayısı D; eşleşmeyen tüm tahmin bileşenleri (aynı GT'yi ikinci kez örten parçalar dahil) YP sayılır:
  F1_1:1 = 2D / (G + N_tahmin).
- Hasta düzeyinde kümelenmiş bootstrap %95 GA (10 000, rng 0): bileşen duyarlılığı, hasta başına YP, kesinlik, bileşen F1 (makale tanımı), F1_1:1.
Girdi: sonuclar/makale/hakem_ek/D_maske_gt_bilesen.csv, D_maske_tahmin_bilesen.csv. Çıktı: sonuclar/makale/hakem3_ek/."""
import os
import numpy as np, pandas as pd

KOD = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(os.path.dirname(KOD), "sonuclar", "makale")
O = os.path.join(S, "hakem3_ek"); os.makedirs(O, exist_ok=True)
G = pd.read_csv(os.path.join(S, "hakem_ek", "D_maske_gt_bilesen.csv"))
P = pd.read_csv(os.path.join(S, "hakem_ek", "D_maske_tahmin_bilesen.csv"))
assert (P.n_gt <= 1).all(), "bir tahmin bileşeni birden fazla GT ile örtüşüyor"


def sayimlar(g, p):
    # hasta başına: G, D, N_tahmin, örtüşen tahmin, YP (makale tanımı: hiçbir GT ile örtüşmeyen)
    a = g.groupby("hasta").agg(G=("gt_id", "size"), D=("bulundu", "sum"))
    b = p.groupby("hasta").agg(N=("p_id", "size"), TP=("ortusur", "sum"))
    a = a.join(b, how="left").fillna(0); a["YP"] = a.N - a.TP
    return a


def olc(c):
    G_, D, N, T, YP = (c[k].sum() for k in ("G", "D", "N", "TP", "YP")); n = len(c)
    return dict(duyarlilik=D / G_, yp_hasta=YP / n, kesinlik=(T / N) if N else np.nan,
                f1_makale=2 * D / (D + YP + G_), f1_birebir=2 * D / (G_ + N), D=int(D), G=int(G_), N=int(N), T=int(T), YP=int(YP),
                parca_fazlasi=int(T - D), n=n)


R = []
for (kume, y), g in G.groupby(["kume", "yontem"]):
    if y not in ("F13", "M1", "M2", "M2-G", "A-G", "F14"): continue
    c = sayimlar(g, P[(P.kume == kume) & (P.yontem == y)]); nok = olc(c)
    rng = np.random.default_rng(0); idx = c.index.values; B = []
    for _ in range(10000):
        cc = c.loc[rng.choice(idx, len(idx), replace=True)]; B.append(olc(cc))
    B = pd.DataFrame(B)
    for k in ("duyarlilik", "yp_hasta", "kesinlik", "f1_makale", "f1_birebir"):
        nok[k + "_alt"], nok[k + "_ust"] = np.nanpercentile(B[k], 2.5), np.nanpercentile(B[k], 97.5)
    R.append(dict(kume=kume, yontem=y, **nok))
R = pd.DataFrame(R); R.to_csv(os.path.join(O, "kumelenmis_bootstrap_birebir_f1.csv"), index=False)
pd.set_option("display.width", 250)
print(R[["kume", "yontem", "D", "G", "N", "T", "YP", "parca_fazlasi", "duyarlilik", "duyarlilik_alt", "duyarlilik_ust", "yp_hasta", "yp_hasta_alt", "yp_hasta_ust",
         "kesinlik", "kesinlik_alt", "kesinlik_ust", "f1_makale", "f1_makale_alt", "f1_makale_ust", "f1_birebir", "f1_birebir_alt", "f1_birebir_ust"]].round(3).to_string(index=False))
