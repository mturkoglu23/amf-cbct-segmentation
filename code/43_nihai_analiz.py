"""
43_nihai_analiz.py: 5 kat nihai analizi (PROTOKOL 2026-11-27 ön kaydı + 2026-12-01/12-03 F14 kayıtları).
- 40 hasta (kat 0–4) ve katlar 1–4 (32 hasta) özet tabloları
- F5 çöküş kuralı, birincil model kuralı (F14 vs F13)
- Birincil model ve F13 vs M1, M2, M8: Wilcoxon (AMF Dice) + Holm; hasta düzeyinde bootstrap %95 GA (10 000; Dice farkı ve bileşen F1 farkı)
Çıktı: sonuclar/nihai/
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(BASE, "sonuclar"); O = os.path.join(S, "nihai"); os.makedirs(O, exist_ok=True)
MODELLER = ["M1", "M2", "M8", "M1K", "M2K", "M8K", "F4K", "F8", "F13U", "F13", "F14F", "F14"]
B, RNG = 10000, np.random.default_rng(0)


def oku(m, k):
    f = "F13UR_kat0_hasta.csv" if (m == "F13U" and k == 0) else f"{m}_kat{k}_hasta.csv"
    return pd.read_csv(os.path.join(S, f)).assign(kat=k)


def f1(d):
    g, b, y = d.amf_gt_bilesen.sum(), d.amf_bulunan_bilesen.sum(), d.amf_yp_bilesen.sum()
    return 2 * b / (b + y + g)


def ozet(d):
    g, b, y = int(d.amf_gt_bilesen.sum()), int(d.amf_bulunan_bilesen.sum()), int(d.amf_yp_bilesen.sum())
    return dict(n=len(d), amf_dice=d.amf_dice.mean(), amf_dice_sd=d.amf_dice.std(), amf_nsd=d.amf_nsd.mean(),
                amf_hd95_medyan=d.amf_hd95.median(), mf_dice=d.mf_dice.mean(), mf_nsd=d.mf_nsd.mean(),
                bulunan=b, gt=g, duyarlilik=b / g, yp=y, yp_hasta=y / len(d), bilesen_f1=f1(d))


def boot(a, b):
    """a, b: aynı hasta sırasında DataFrame. Dice farkı ve F1 farkı için %95 GA."""
    n = len(a); dd, ff = [], []
    A = a[["amf_dice", "amf_gt_bilesen", "amf_bulunan_bilesen", "amf_yp_bilesen"]].values
    Bm = b[["amf_dice", "amf_gt_bilesen", "amf_bulunan_bilesen", "amf_yp_bilesen"]].values
    def F(X): return 2 * X[:, 2].sum() / (X[:, 2].sum() + X[:, 3].sum() + X[:, 1].sum())
    for _ in range(B):
        i = RNG.integers(0, n, n); dd.append(A[i, 0].mean() - Bm[i, 0].mean()); ff.append(F(A[i]) - F(Bm[i]))
    return np.percentile(dd, [2.5, 97.5]), np.percentile(ff, [2.5, 97.5])


def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def karsilastir(R, ana, refler, ad):
    rows = []
    for r in refler:
        a = R[ana]; b = R[r].loc[a.index]
        p = wilcoxon(a.amf_dice, b.amf_dice).pvalue
        gd, gf = boot(a, b)
        rows.append(dict(karsilastirma=f"{ana} vs {r}", dice_fark=a.amf_dice.mean() - b.amf_dice.mean(), dice_ga_alt=gd[0], dice_ga_ust=gd[1],
                         f1_fark=f1(a) - f1(b), f1_ga_alt=gf[0], f1_ga_ust=gf[1], iyi=int((a.amf_dice > b.amf_dice).sum()),
                         kotu=int((a.amf_dice < b.amf_dice).sum()), p_wilcoxon=p))
    df = pd.DataFrame(rows); df["p_holm"] = holm(df.p_wilcoxon.values); df.to_csv(os.path.join(O, f"{ad}.csv"), index=False)
    return df


def main():
    sonuc = {}
    for kapsam, ks in (("40hasta", range(5)), ("kat1_4", range(1, 5))):
        R = {m: pd.concat([oku(m, k) for k in ks]).set_index("hasta").sort_index() for m in MODELLER}
        T = pd.DataFrame({m: ozet(R[m]) for m in MODELLER}).T; T.to_csv(os.path.join(O, f"ozet_{kapsam}.csv"))
        print(f"\n=== Özet {kapsam} ===\n", T[["n", "amf_dice", "amf_nsd", "mf_dice", "bulunan", "gt", "yp", "bilesen_f1"]].round(3).to_string())
        sonuc[kapsam] = R
    # Kat bazında
    K = pd.DataFrame({(m, k): ozet(oku(m, k)) for m in MODELLER for k in range(5)}).T
    K.to_csv(os.path.join(O, "kat_bazinda.csv"))
    # F5 çöküş kuralı: her dış katta F5 olasılığı >= 0,5 olan ve GT ile örtüşen aday bileşen sayısı
    cok = {}
    for k in range(5):
        c = pd.read_csv(os.path.join(S, f"F14_kat{k}_bilesenler.csv"))
        cok[k] = int(((c.goren_f1 == 1) & (c.gercek == 1)).sum())
    cokme = sum(v == 0 for v in cok.values())
    print("\nF5 çöküş kontrolü (GT ile örtüşen, F5 >= 0,5 bileşen):", cok, "→ çöken dış kat:", cokme)
    R = sonuc["40hasta"]
    f14_ok = cokme < 2 and f1(R["F14"]) >= f1(R["F13"]) and R["F14"].amf_dice.mean() >= R["F13"].amf_dice.mean()
    birincil = "F14" if f14_ok else "F13"
    print(f"Birincil model kuralı: F14 F1 {f1(R['F14']):.3f} vs F13 {f1(R['F13']):.3f}; Dice {R['F14'].amf_dice.mean():.3f} vs {R['F13'].amf_dice.mean():.3f} → birincil {birincil}")
    for kapsam in ("40hasta", "kat1_4"):
        R = sonuc[kapsam]
        for ana in ("F13", "F14"):
            df = karsilastir(R, ana, ["M1", "M2", "M8"], f"{ana}_vs_ref_{kapsam}")
            print(f"\n=== {ana} vs referanslar ({kapsam}) ===\n", df.round(3).to_string(index=False))
        df = karsilastir(R, "F14", ["F13"], f"F14_vs_F13_{kapsam}")
        print(f"\n=== F14 vs F13 ({kapsam}, keşifsel) ===\n", df.round(3).to_string(index=False))
        df = karsilastir(R, "F13", ["F13U", "F8", "F4K"], f"F13_ablasyon_{kapsam}")
        print(f"\n=== F13 ablasyon ({kapsam}, keşifsel) ===\n", df.round(3).to_string(index=False))
    json.dump(dict(f5_cokme=cok, cokme_kat=cokme, birincil=birincil), open(os.path.join(O, "karar.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
