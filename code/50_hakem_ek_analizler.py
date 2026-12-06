"""
50_hakem_ek_analizler.py: Hakem raporu (makale/hakem/01_hakem_raporu.md) ve doğrulaması (02_dogrulama.md) için
post-hoc / tanımlayıcı ek analizler. SALT OKUMA: hiçbir görüntü, maske, sonuç CSV'si veya betik değiştirilmez;
eğitim ve nnU-Net çıkarımı yoktur. Çıktılar yalnız sonuclar/makale/hakem_ek/ klasörüne yazılır.

Bölümler
  A  Hasta bazlı CSV'lerden eşleşmiş karşılaştırmalar (çöken kat dışı duyarlılık, F13 vs M2-G / A-G),
     kesin Wilcoxon p, rank-biserial, medyan (IQR), NSD SS, HD95 katkı veren hasta sayısı, kesin GA'lar, FOV alt grubu
  B  Hakem (arbiter) analizleri: kat-dışı AUC, kesinlik/duyarlılık, tek öznitelik AUC'leri, basit eşik tabanları,
     kat bazında hakem eşiği yeniden seçimi (34_f13_hakem.py secim() kopyası), test hakemi öznitelik önemleri
  C  Eğitim günlükleri: epok süresi toplamları, plato (epok 101–150 vs 201–250), çöküş ölçütü duyarlılığı, Fisher testleri
  D  Kayıtlı maskeler (önbellekli): network A kapısız/kapılı ölçütleri, sıkı (>=%10) eşleştirme, bire bir sayımlar,
     bileşen kesinliği, boyut dilimleri, kapı/MF denetimleri (GT yalnız tanı amaçlı), orta hat denetimi
  E  Ek tablo S1 ve S2 (kat 0 keşif aşaması) var olan kat 0 CSV'lerinden

Bootstrap kuralı: her karşılaştırma için ayrı np.random.default_rng(0), 10.000 hasta düzeyinde eşleşmiş yeniden örnekleme,
yüzdelik GA (43_nihai_analiz.py ile aynı tanımlar; 43 tek üreteci ardışık kullandığı için onun GA'ları üçüncü basamakta
farklı olabilir; ön kayıtlı Table 3 değerleri değiştirilmez).
Kullanım: python 50_hakem_ek_analizler.py [--maske-yeniden]
"""
import os, re, sys, glob, json, ast
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.stats import wilcoxon, fisher_exact, binomtest, chi2
from scipy.spatial import cKDTree

BASE = r"C:\Users\user\Desktop\amf_project\deneyler"
S = os.path.join(BASE, "sonuclar"); O = os.path.join(S, "makale", "hakem_ek"); os.makedirs(O, exist_ok=True)
D = "D:/amf_deneyler"; NR = f"{D}/nnUNet_results"
B = 10000; R = 48; TOL = 2.0; S26 = np.ones((3, 3, 3), bool)
OZET = []  # (anahtar, değer) satırları -> ozet.md


def kaydet(ad, df):
    df.to_csv(os.path.join(O, ad), index=False); return df


def yaz(baslik, metin):
    OZET.append(f"\n### {baslik}\n\n{metin}\n"); print(f"\n=== {baslik} ===\n{metin}", flush=True)


# ------------------------------------------------------------------------------------------------------------------
# Ortak: hasta CSV okuma (43_nihai_analiz.py ile aynı kural)
# ------------------------------------------------------------------------------------------------------------------
def oku(m, k):
    f = "F13UR_kat0_hasta.csv" if (m == "F13U" and k == 0) else f"{m}_kat{k}_hasta.csv"
    return pd.read_csv(os.path.join(S, f)).assign(kat=k)


def cv(m, ks=range(5)):
    return pd.concat([oku(m, k) for k in ks]).set_index("hasta").sort_index()


def kt(m):
    return pd.read_csv(os.path.join(S, f"KT_{m}_hasta.csv")).assign(kat=-1).set_index("hasta").sort_index()


def f1(d):
    g, b, y = d.amf_gt_bilesen.sum(), d.amf_bulunan_bilesen.sum(), d.amf_yp_bilesen.sum()
    return 2 * b / (b + y + g)


def boot(a, b):
    rng = np.random.default_rng(0); n = len(a)
    A = a[["amf_dice", "amf_gt_bilesen", "amf_bulunan_bilesen", "amf_yp_bilesen"]].values.astype(float)
    Bm = b[["amf_dice", "amf_gt_bilesen", "amf_bulunan_bilesen", "amf_yp_bilesen"]].values.astype(float)
    F = lambda X: 2 * X[:, 2].sum() / (X[:, 2].sum() + X[:, 3].sum() + X[:, 1].sum())
    dd, ff = np.empty(B), np.empty(B)
    for t in range(B):
        i = rng.integers(0, n, n); dd[t] = A[i, 0].mean() - Bm[i, 0].mean(); ff[t] = F(A[i]) - F(Bm[i])
    return np.percentile(dd, [2.5, 97.5]), np.percentile(ff, [2.5, 97.5]), float((ff == 0).mean())


def rank_biserial(d):
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0: return np.nan
    r = pd.Series(np.abs(d)).rank().values
    rp, rm = r[d > 0].sum(), r[d < 0].sum(); return (rp - rm) / (rp + rm)


def p_kesin(a, b):
    d = np.asarray(a, float) - np.asarray(b, float); d = d[d != 0]
    if len(d) == 0: return 1.0
    return float(wilcoxon(d, method="exact").pvalue)


def karsilastir(a, b, etiket, kume):
    b = b.loc[a.index]
    d = a.amf_dice.values - b.amf_dice.values
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a.amf_dice, b.amf_dice).pvalue)
    gd, gf, sifir = boot(a, b)
    ga, gb = a.amf_gt_bilesen.sum(), b.amf_gt_bilesen.sum()
    return dict(kume=kume, karsilastirma=etiket, n=len(a), dice_a=a.amf_dice.mean(), dice_b=b.amf_dice.mean(),
                dice_fark=d.mean(), dice_ga_alt=gd[0], dice_ga_ust=gd[1],
                f1_a=f1(a), f1_b=f1(b), bulunan_a=int(a.amf_bulunan_bilesen.sum()), yp_a=int(a.amf_yp_bilesen.sum()),
                bulunan_b=int(b.amf_bulunan_bilesen.sum()), yp_b=int(b.amf_yp_bilesen.sum()), gt=int(ga),
                f1_fark=f1(a) - f1(b), f1_ga_alt=gf[0], f1_ga_ust=gf[1], f1_boot_sifir_payi=sifir,
                iyi=int((d > 0).sum()), kotu=int((d < 0).sum()), esit=int((d == 0).sum()),
                p_wilcoxon=p, p_kesin_sifirlar_atilarak=p_kesin(a.amf_dice, b.amf_dice), rank_biserial=rank_biserial(d))


def fmt_k(r):
    return (f"{r['karsilastirma']} [{r['kume']}, n={r['n']}]: Dice {r['dice_a']:.3f} vs {r['dice_b']:.3f}, fark {r['dice_fark']:+.3f} "
            f"[{r['dice_ga_alt']:.3f}; {r['dice_ga_ust']:.3f}]; F1 {r['f1_a']:.3f} ({r['bulunan_a']}/{r['gt']}, YP {r['yp_a']}) vs "
            f"{r['f1_b']:.3f} ({r['bulunan_b']}/{r['gt']}, YP {r['yp_b']}), fark {r['f1_fark']:+.3f} [{r['f1_ga_alt']:.3f}; {r['f1_ga_ust']:.3f}]; "
            f"iyi/kötü/eşit {r['iyi']}/{r['kotu']}/{r['esit']}; p {r['p_wilcoxon']:.3f}; p_kesin {r['p_kesin_sifirlar_atilarak']:.4f}; "
            f"r_rb {r['rank_biserial']:.3f}")


# ------------------------------------------------------------------------------------------------------------------
# A. CSV tabanlı analizler
# ------------------------------------------------------------------------------------------------------------------
def bolum_A():
    rows = []
    F13 = cv("F13"); M1 = cv("M1"); M2 = cv("M2"); M2K = cv("M2K"); F4K = cv("F4K"); M8 = cv("M8")
    k_m2 = [0, 2, 3, 4]; k_m1 = [0, 1, 3, 4]
    # MAJ-1a: çöken referans katları dışlanarak
    rows.append(karsilastir(cv("F13", k_m2), cv("M2", k_m2), "F13 vs M2", "CV, M2'nin çökmediği katlar (0,2,3,4)"))
    rows.append(karsilastir(cv("F13", k_m1), cv("M1", k_m1), "F13 vs M1", "CV, M1'in çökmediği katlar (0,1,3,4)"))
    # MAJ-3b: F13 vs M2-G ve A-G
    rows.append(karsilastir(F13, M2K, "F13 vs M2-G", "CV, 40"))
    rows.append(karsilastir(cv("F13", range(1, 5)), cv("M2K", range(1, 5)), "F13 vs M2-G", "CV katlar 1-4, 32"))
    rows.append(karsilastir(cv("F13", k_m2), cv("M2K", k_m2), "F13 vs M2-G", "CV, M2'nin çökmediği katlar, 32"))
    rows.append(karsilastir(kt("F13"), kt("M2K"), "F13 vs M2-G", "Test, 10"))
    rows.append(karsilastir(cv("F13", k_m2), cv("F4K", k_m2), "F13 vs A-G", "CV, M2'nin çökmediği katlar, 32"))
    # A-G test: kayıtlı CSV yok -> D bölümünde maskelerden üretilen hasta tablosuyla yapılır (bolum_D_sonra)
    # MIN-4: ön kayıtlı dokuz karşılaştırmanın kesin p ve rank-biserial değerleri (nokta tahminleri yeniden üretim denetimi)
    for kume, ks in (("CV, 40", range(5)), ("CV katlar 1-4, 32", range(1, 5))):
        for r in ("M1", "M2", "M8"):
            rows.append(karsilastir(cv("F13", ks), cv(r, ks), f"F13 vs {r} (ön kayıtlı)", kume))
    for r in ("M1", "M2", "M8"):
        rows.append(karsilastir(kt("F13"), kt(r), f"F13 vs {r} (ön kayıtlı)", "Test, 10"))
    # MIN-5 için: tablo 4b ablasyon 0,000 alt sınırları
    rows.append(karsilastir(kt("F13"), kt("F13U"), "F13 vs Consensus", "Test, 10"))
    rows.append(karsilastir(kt("F13"), kt("F13F"), "F13 vs Fusion-G", "Test, 10"))
    K = kaydet("A_karsilastirmalar.csv", pd.DataFrame(rows))
    yaz("A1. Eşleşmiş karşılaştırmalar (post hoc; her biri default_rng(0), 10.000)", "\n".join("- " + fmt_k(r) for r in K.to_dict("records")))

    # MIN-6: medyan (IQR), Dice=0 hasta sayısı, NSD SS; MAJ-7b: HD95'e katkı veren hasta sayısı
    yon = {"M1": "M1", "M2": "M2", "M8": "M8", "M1-G": "M1K", "M2-G": "M2K", "M8-G": "M8K", "A-G": "F4K", "Fusion-G": "F8",
           "Consensus": "F13U", "F13": "F13", "F14": "F14"}
    yon_t = {"M1": "M1", "M2": "M2", "M8": "M8", "M1-G": "M1K", "M2-G": "M2K", "M8-G": "M8K", "Fusion-G": "F13F",
             "Consensus": "F13U", "F13": "F13", "F14": "F14"}
    rr = []
    for kume, sozluk, fn in (("CV", yon, cv), ("Test", yon_t, kt)):
        for ad, m in sozluk.items():
            d = fn(m); q = d.amf_dice.quantile([.25, .5, .75]).values
            rr.append(dict(kume=kume, yontem=ad, n=len(d), dice_ort=d.amf_dice.mean(), dice_ss=d.amf_dice.std(), dice_medyan=q[1],
                           dice_q1=q[0], dice_q3=q[2], dice_sifir_n=int((d.amf_dice == 0).sum()), nsd_ort=d.amf_nsd.mean(),
                           nsd_ss=d.amf_nsd.std(), hd95_medyan=d.amf_hd95.median(), hd95_n=int(d.amf_hd95.notna().sum()),
                           mf_dice=d.mf_dice.mean()))
    T = kaydet("A_ozet_istatistik.csv", pd.DataFrame(rr))
    yaz("A2. Medyan (IQR), Dice=0 sayısı, NSD SS, HD95 n", T.round(3).to_string(index=False))

    # MAJ-8a / MIN-18: kesin GA'lar
    def taraf(m, kume):
        if kume == "CV":
            fs = ["F13UR_kat0_taraf.csv" if (m == "F13U" and k == 0) else f"{m}_kat{k}_taraf.csv" for k in range(5)]
        else:
            fs = [f"KT_{m}_taraf.csv"]
        return pd.concat([pd.read_csv(os.path.join(S, f)) for f in fs])
    def cp(k, n):
        ci = binomtest(int(k), int(n)).proportion_ci(method="exact"); return ci.low, ci.high
    def pois(k, n):
        lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2; hi = chi2.ppf(0.975, 2 * k + 2) / 2; return lo / n, hi / n
    gr = []
    for ad, m in (("F13", "F13"), ("M2", "M2"), ("M2-G", "M2K"), ("M1", "M1"), ("M8", "M8"), ("F14", "F14")):
        for kume, fn in (("CV", cv), ("Test", kt)):
            d = fn(m); t = taraf(m, kume)
            b, g, y, n = int(d.amf_bulunan_bilesen.sum()), int(d.amf_gt_bilesen.sum()), int(d.amf_yp_bilesen.sum()), len(d)
            tp = int((t.gt_amf & t.pred_amf).sum()); pos = int(t.gt_amf.sum()); tn = int((~t.gt_amf & ~t.pred_amf).sum()); neg = int((~t.gt_amf).sum())
            gr.append(dict(yontem=ad, kume=kume, bulunan=b, gt=g, duy=b / g, duy_alt=cp(b, g)[0], duy_ust=cp(b, g)[1],
                           yp=y, n=n, yp_hasta=y / n, yp_alt=pois(y, n)[0], yp_ust=pois(y, n)[1],
                           taraf_tp=tp, taraf_poz=pos, taraf_duy=tp / pos, tduy_alt=cp(tp, pos)[0], tduy_ust=cp(tp, pos)[1],
                           taraf_tn=tn, taraf_neg=neg, taraf_ozg=tn / neg, tozg_alt=cp(tn, neg)[0], tozg_ust=cp(tn, neg)[1]))
    G = kaydet("A_kesin_GA.csv", pd.DataFrame(gr))
    yaz("A3. Clopper-Pearson / Poisson %95 GA (hasta içi kümelenme hesaba katılmadı)", G.round(3).to_string(index=False))

    # MAJ-6b: FOV alt grubu (CSV)
    bt = pd.read_csv(os.path.join(BASE, "bolme", "bolme_tablosu.csv")).set_index("hasta")
    fr = []
    for ad, m in (("M1", "M1"), ("M2", "M2"), ("M2-G", "M2K"), ("A-G", "F4K"), ("F13", "F13")):
        d = cv(m)
        for grp, msk in (("genis FOV", bt.loc[d.index, "fov_farkli"].values == 1), ("standart FOV", bt.loc[d.index, "fov_farkli"].values == 0)):
            x = d[msk]
            fr.append(dict(yontem=ad, grup=grp, n=len(x), gt=int(x.amf_gt_bilesen.sum()), dice=x.amf_dice.mean(),
                           bulunan=int(x.amf_bulunan_bilesen.sum()), yp=int(x.amf_yp_bilesen.sum()), mf_dice=x.mf_dice.mean()))
    for ad, m in (("M1", "M1"), ("M2", "M2"), ("M2-G", "M2K"), ("F13", "F13")):
        x = kt(m); w = [h for h in x.index if bt.loc[h, "fov_farkli"] == 1]
        for h in w:
            r = x.loc[h]; fr.append(dict(yontem=ad, grup=f"test genis FOV ({h})", n=1, gt=int(r.amf_gt_bilesen), dice=r.amf_dice,
                                         bulunan=int(r.amf_bulunan_bilesen), yp=int(r.amf_yp_bilesen), mf_dice=r.mf_dice))
    Fv = kaydet("A_fov_alt_grup.csv", pd.DataFrame(fr))
    yaz("A4. FOV alt grubu (tanımlayıcı)", Fv.round(3).to_string(index=False))

    # MAJ-8c: test hastalarında ham çıktı boş mu
    rows = []
    for m in ("M1", "M2", "M8", "F13"):
        x = kt(m)
        for h in ("hasta_002", "hasta_047"):
            rows.append(dict(yontem=m, hasta=h, amf_pred_vox=int(x.loc[h, "amf_pred_vox"]), mf_dice=x.loc[h, "mf_dice"],
                             gt_bilesen=int(x.loc[h, "amf_gt_bilesen"]), fov=int(bt.loc[h, "fov_farkli"]), boyut=bt.loc[h, "goruntu_boyutu"]))
    E = kaydet("A_test_basarisiz_hastalar.csv", pd.DataFrame(rows))
    yaz("A5. Her yöntemin başarısız olduğu iki test hastası", E.to_string(index=False))
    return K


# ------------------------------------------------------------------------------------------------------------------
# B. Hakem analizleri
# ------------------------------------------------------------------------------------------------------------------
OZ = ["hacim", "f4_ort", "f4_maks", "f1_ort", "f1_maks", "goren_f1", "mf_uzak", "bz", "by", "bx", "uzama", "yog_ort", "yog_std", "taraf_n"]


def RF():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1)


def bil_oku(k, tur):
    f = f"F13R_kat0_bilesenler_{tur}.csv" if k == 0 else f"F13_kat{k}_bilesenler_{tur}.csv"
    d = pd.read_csv(os.path.join(S, f)); d["gt_idler"] = d.gt_idler.apply(ast.literal_eval); d["kat"] = k; return d


def f1_bil(rows, ngt, kabul):  # 34_f13_hakem.py f1()
    found = set(); fp = 0
    for r, a in zip(rows, kabul):
        if not a: continue
        if r["gt_idler"]: found |= {(r["hasta"], i) for i in r["gt_idler"]}
        else: fp += 1
    tp = len(found); return 2 * tp / max(2 * tp + fp + (ngt - tp), 1), tp, fp


def secim(E, ngt):  # 34_f13_hakem.py secim() birebir
    from sklearn.model_selection import GroupKFold
    df = pd.DataFrame(E); U = df[df.uzlasi == 0].reset_index(drop=True)
    if U.gercek.sum() < 5: return None
    X, y, g = U[OZ].values, U.gercek.values, U.hasta.values
    oof = np.zeros(len(U))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = RF().fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    pmap = {(r.hasta, r.bilesen): p for r, p in zip(U.itertuples(), oof)}
    kab = lambda e: [r["uzlasi"] == 1 or pmap[(r["hasta"], r["bilesen"])] >= e for r in E]
    sk = [(f1_bil(E, ngt, kab(e))[0], e) for e in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    best = max(x for x, _ in sk); esik = max(e for x, e in sk if x == best)
    return f1_bil(E, ngt, kab(esik)), esik, U


def bolum_B():
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    gtn = pd.concat([oku("M2", k) for k in range(5)]).set_index("hasta")  # hasta -> amf_gt_bilesen, kat
    V = pd.concat([bil_oku(k, "dogrulama") for k in range(5)], ignore_index=True)
    U = V[V.uzlasi == 0].reset_index(drop=True)
    out = []
    auc = roc_auc_score(U.gercek, U.olasilik)
    hs = U.hasta.unique(); rng = np.random.default_rng(0); bs = []
    grp = {h: U.index[U.hasta == h].values for h in hs}
    for _ in range(B):
        i = np.concatenate([grp[h] for h in rng.choice(hs, len(hs), replace=True)])
        y = U.gercek.values[i]
        if y.min() == y.max(): continue
        bs.append(roc_auc_score(y, U.olasilik.values[i]))
    ga = np.percentile(bs, [2.5, 97.5])
    kat_auc = {k: (roc_auc_score(x.gercek, x.olasilik) if x.gercek.nunique() == 2 else np.nan, int(x.gercek.sum()), len(x))
               for k, x in U.groupby("kat")}
    acc = U.olasilik >= 0.5
    tp = int((acc & (U.gercek == 1)).sum())
    lines = [f"Kat-dışı uyuşmazlık bileşenleri: {len(U)} ({int(U.gercek.sum())} gerçek), hasta {len(hs)}",
             f"Havuzlanmış ROC AUC {auc:.3f}; hasta düzeyinde bootstrap %95 GA {ga[0]:.2f}-{ga[1]:.2f} (geçerli yeniden örnekleme {len(bs)})",
             "Kat bazında AUC (AUC, gerçek, n): " + "; ".join(f"kat {k}: {v[0]:.2f}, {v[1]}, {v[2]}" for k, v in kat_auc.items()),
             f"0,5 eşiği: kabul {int(acc.sum())}, bunların gerçek olanı {tp} (kesinlik {tp / acc.sum():.2f}); gerçek {int(U.gercek.sum())}, kabul edilen gerçek {tp} (duyarlılık {tp / U.gercek.sum():.2f})"]
    U = U.assign(maxp=np.maximum(U.f4_maks, U.f1_maks))
    tek = {o: roc_auc_score(U.gercek, U[o]) for o in ["f4_ort", "hacim", "yog_std", "f4_maks", "maxp", "f1_maks", "mf_uzak", "yog_ort", "f1_ort"]}
    lines.append("Tek öznitelik AUC: " + "; ".join(f"{k} {v:.3f}" for k, v in tek.items()))
    out += [dict(analiz="auc_havuz", deger=auc, alt=ga[0], ust=ga[1])] + [dict(analiz=f"auc_tek_{k}", deger=v) for k, v in tek.items()]

    # Basit eşik tabanları: uzlaşı kabul + uyuşmazlıkta öznitelik >= t; t her dış katta iç adaylarda (eğitim tablosu) seçilir
    def taban(oz):
        top_f, top_tp, top_fp = 0, 0, 0; esikler = []
        bul = set(); fp = 0
        for k in range(5):
            Ei = bil_oku(k, "egitim"); Ei = Ei.assign(maxp=np.maximum(Ei.f4_maks, Ei.f1_maks))
            egit_h = [h for h in gtn.index if gtn.loc[h, "kat"] != k]; ngt = int(gtn.loc[egit_h, "amf_gt_bilesen"].sum())
            E = Ei.to_dict("records"); Ui = Ei[Ei.uzlasi == 0]
            adaylar = sorted(set(Ui[oz].tolist())) + [np.inf]
            sk = [(f1_bil(E, ngt, [r["uzlasi"] == 1 or r[oz] >= t for r in E])[0], t) for t in adaylar]
            best = max(x for x, _ in sk); t = max(e for x, e in sk if x == best); esikler.append(t)
            Vk = V[V.kat == k].assign(maxp=lambda z: np.maximum(z.f4_maks, z.f1_maks))
            for r in Vk.to_dict("records"):
                if r["uzlasi"] == 1 or r[oz] >= t:
                    if r["gt_idler"]: bul |= {(r["hasta"], i) for i in r["gt_idler"]}
                    else: fp += 1
        tp = len(bul); return tp, fp, 2 * tp / (2 * tp + fp + (75 - tp)), esikler
    for oz in ("maxp", "hacim", "f4_ort"):
        tp, fp, f, es = taban(oz)
        lines.append(f"Taban '{oz} >= t' (t iç kümede): {tp}/75, YP {fp}, F1 {f:.3f}; eşikler {['%.3g' % e for e in es]}")
        out.append(dict(analiz=f"taban_{oz}", deger=f, bulunan=tp, yp=fp))
    # karşılaştırma satırları
    def kural(fn):
        bul = set(); fp = 0
        for r in V.to_dict("records"):
            if fn(r):
                if r["gt_idler"]: bul |= {(r["hasta"], i) for i in r["gt_idler"]}
                else: fp += 1
        tp = len(bul); return tp, fp, 2 * tp / (2 * tp + fp + 75 - tp)
    for ad, fn in (("RF hakem (donmuş 0,5)", lambda r: r["uzlasi"] == 1 or r["olasilik"] >= 0.5), ("yalnız uzlaşı", lambda r: r["uzlasi"] == 1),
                   ("tüm adaylar", lambda r: True)):
        tp, fp, f = kural(fn); lines.append(f"{ad}: {tp}/75, YP {fp}, F1 {f:.3f}"); out.append(dict(analiz=ad, deger=f, bulunan=tp, yp=fp))

    # MAJ-2b: hakem eşiğinin kat bazında yeniden seçimi (aday eşiği 0,3 sabit)
    esik_k = {}; ic = {}
    for k in range(5):
        Ei = bil_oku(k, "egitim"); egit_h = [h for h in gtn.index if gtn.loc[h, "kat"] != k]
        ngt = int(gtn.loc[egit_h, "amf_gt_bilesen"].sum())
        r = secim(Ei.to_dict("records"), ngt)
        (fs, tp_, fp_), esik, _ = r; esik_k[k] = esik; ic[k] = (fs, tp_, fp_, ngt)
    bul = set(); fp = 0; katsat = []
    for k in range(5):
        Vk = V[V.kat == k]; bk = set(); fk = 0; bk0 = set(); fk0 = 0
        for r in Vk.to_dict("records"):
            if r["uzlasi"] == 1 or r["olasilik"] >= esik_k[k]:
                if r["gt_idler"]: bk |= {(r["hasta"], i) for i in r["gt_idler"]}
                else: fk += 1
            if r["uzlasi"] == 1 or r["olasilik"] >= 0.5:
                if r["gt_idler"]: bk0 |= {(r["hasta"], i) for i in r["gt_idler"]}
                else: fk0 += 1
        gk = int(gtn[gtn.kat == k].amf_gt_bilesen.sum())
        katsat.append(f"kat {k}: eşik {esik_k[k]:.2f} (iç F1 {ic[k][0]:.3f}, iç GT {ic[k][3]}) -> {len(bk)}/{gk} YP {fk} (donmuş: {len(bk0)}/{gk} YP {fk0})")
        bul |= bk; fp += fk
    tp = len(bul); f = 2 * tp / (2 * tp + fp + 75 - tp)
    lines.append("Kat bazında yeniden seçilen hakem eşikleri: " + " | ".join(katsat))
    lines.append(f"Havuzlanmış ÇD (kat bazında eşik): {tp}/75, YP {fp}, bileşen F1 {f:.3f}")
    out.append(dict(analiz="kat_bazinda_esik", deger=f, bulunan=tp, yp=fp, esikler=json.dumps(esik_k)))

    # Test hakemi: 106 bileşenle eğitim, safsızlık önemleri, hasta gruplu OOF AUC; test AUC
    Ut = V[V.uzlasi == 0].reset_index(drop=True)
    rf = RF().fit(Ut[OZ].values, Ut.gercek.values)
    imp = pd.Series(rf.feature_importances_, index=OZ).sort_values(ascending=False)
    oof = np.zeros(len(Ut))
    for tr, te in GroupKFold(5).split(Ut[OZ].values, Ut.gercek.values, Ut.hasta.values):
        oof[te] = RF().fit(Ut[OZ].values[tr], Ut.gercek.values[tr]).predict_proba(Ut[OZ].values[te])[:, 1]
    T = pd.read_csv(os.path.join(S, "kilitli_test", "F13_bilesenler.csv")); T["gt_idler"] = T.gt_idler.apply(ast.literal_eval)
    Tu = T[T.uzlasi == 0]
    t_auc = roc_auc_score(Tu.gercek, Tu.olasilik) if Tu.gercek.nunique() == 2 else np.nan
    lines.append("Test hakemi safsızlık önemi: " + "; ".join(f"{k} {v:.3f}" for k, v in imp.items()))
    lines.append(f"network B öznitelikleri (f1_ort, f1_maks, goren_f1) toplam önem {imp[['f1_ort', 'f1_maks', 'goren_f1']].sum():.3f}")
    lines.append(f"106 bileşende hasta gruplu 5 katlı OOF AUC {roc_auc_score(Ut.gercek, oof):.3f}")
    lines.append(f"Test: uyuşmazlık adayı {len(Tu)}, gerçek {int(Tu.gercek.sum())}, kabul edilen {int(Tu.kabul.sum())}, kabul edilen gerçek {int((Tu.kabul & Tu.gercek).sum())}; test AUC {t_auc:.2f}")
    # test: kaçırılan GT bileşenleri aday olabildi mi
    T2 = T[T.hasta.isin(["hasta_002", "hasta_047"])]
    lines.append("hasta_002/047 test adayları: " + "; ".join(f"{r.hasta} hacim {r.hacim} f4_maks {r.f4_maks:.2f} f1_maks {r.f1_maks:.2g} gerçek {r.gercek} olasılık {r.olasilik:.2f}" for r in T2.itertuples()))
    bulunan_t = {(r["hasta"], i) for r in T.to_dict("records") if r["kabul"] for i in r["gt_idler"]}
    aday_t = {(r["hasta"], i) for r in T.to_dict("records") for i in r["gt_idler"]}
    lines.append(f"Test: herhangi bir adayla örtüşen GT bileşeni {len(aday_t)}, kabul edilenlerle bulunan {len(bulunan_t)} (GT 20)")
    out += [dict(analiz=f"onem_{k}", deger=v) for k, v in imp.items()]
    kaydet("B_hakem.csv", pd.DataFrame(out))
    yaz("B. Hakem analizleri (post hoc)", "\n".join("- " + s for s in lines))


# ------------------------------------------------------------------------------------------------------------------
# C. Eğitim günlükleri
# ------------------------------------------------------------------------------------------------------------------
KOS = {("Dataset501_AMF", "AMF_nnUNet__nnUNetPlans__3d_fullres"): ("M2", 0, False),
       ("Dataset501_AMF", "AMF_nnUNet__nnUNetPlans__2d"): ("M1", 0, False),
       ("Dataset501_AMF", "AMF_nnUNet__nnUNetResEncUNetMPlans__3d_fullres"): ("M8", 0, False),
       ("Dataset505_AMFFK", "AMF_nnUNet__nnUNetPlans__3d_fullres"): ("Network B", 1, False),
       ("Dataset501_AMF", "AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres"): ("Network A", 0, True),
       ("Dataset505_AMFFK", "AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres"): ("Region-based MIL (F14)", 1, True)}


def bolum_C():
    runs = []
    for (ds, tr), (ad, idx, mil) in KOS.items():
        for fd in sorted(glob.glob(f"{NR}/{ds}/{tr}/fold_*"), key=lambda s: int(s.split("_")[-1])):
            f = int(fd.split("_")[-1]); vals = {}; et = 0.0; ets = []
            for lg in sorted(glob.glob(f"{fd}/training_log_*.txt")):
                ep = None
                for line in open(lg, encoding="utf-8", errors="ignore"):
                    m = re.search(r"Epoch (\d+)", line)
                    if m: ep = int(m.group(1))
                    m = re.search(r"Epoch time: ([\d.]+) s", line)
                    if m: et += float(m.group(1)); ets.append(float(m.group(1)))
                    m = re.search(r"Pseudo dice (\[.*\])", line)
                    if m and ep is not None:
                        v = [float(x) for x in re.findall(r"float32\(([^)]+)\)", m.group(1))]; vals[ep] = v[idx]
            if not vals or not os.path.exists(f"{fd}/checkpoint_final.pth"): continue
            runs.append(dict(model=ad, mil=mil, fold=f, rol="outer" if f <= 4 else "inner", vals=vals, saat=et / 3600, medyan_epok=np.median(ets)))
    lines = []
    # epok süresi toplamları
    for ad in ["M1", "M2", "M8", "Network A", "Network B", "Region-based MIL (F14)"]:
        x = [r for r in runs if r["model"] == ad]
        lines.append(f"{ad}: {len(x)} eğitim, toplam {sum(r['saat'] for r in x):.1f} saat (eğitim başına ort. {np.mean([r['saat'] for r in x]):.1f}); "
                     f"medyan epok {np.median([r['medyan_epok'] for r in x]):.0f} s; tek tek: {', '.join('%.1f' % r['saat'] for r in x)}")
    ab = [r for r in runs if r["model"] in ("Network A", "Network B")]
    lines.append(f"F13 (A+B) toplam {sum(r['saat'] for r in ab):.1f} saat, {len(ab)} eğitim")
    # çöküş sınıflandırması ve duyarlılık
    def cok(r, esik, pencere):
        e = sorted(r["vals"]); s = [r["vals"][i] for i in e[-pencere:]]; return np.mean(s) < esik
    temel = {(r["model"], r["fold"]): cok(r, 0.01, 25) for r in runs}
    deg = 0
    for esik in (0.01, 0.05, 0.10):
        for p in (1, 5, 10, 25, 50, 100):
            c = {(r["model"], r["fold"]): cok(r, esik, p) for r in runs}
            if c != temel: deg += 1
    son25 = {(r["model"], r["fold"]): np.mean([r["vals"][i] for i in sorted(r["vals"])[-25:]]) for r in runs}
    cokenler = [k for k, v in temel.items() if v]
    lines.append(f"Çöküş (0,01; son 25): {len(cokenler)}/{len([r for r in runs if not r['mil']])} MIL'siz, "
                 f"{sum(temel[(r['model'], r['fold'])] for r in runs if r['mil'])}/{len([r for r in runs if r['mil']])} MIL'li")
    lines.append(f"Çöken koşuların son-25 ortalaması en büyük {max(son25[k] for k in cokenler):.4f}; çökmeyenlerde en küçük {min(v for k, v in son25.items() if k not in cokenler):.3f}")
    lines.append(f"Eşik {{0,01; 0,05; 0,10}} x pencere {{1,5,10,25,50,100}} = 18 birleşimden sınıflandırmanın değiştiği birleşim sayısı: {deg}")
    ce = []
    for r in runs:
        if not temel[(r["model"], r["fold"])]: continue
        e = sorted(r["vals"]); nz = [i for i in e if r["vals"][i] > 0]
        ce.append(None if not nz else nz[-1] + 1)
    lines.append(f"Çöken koşularda son sıfır olmayan epok (çöküş epoğu): {sorted([c for c in ce if c is not None])}; hiç öğrenmeyen: {sum(c is None for c in ce)}")
    # plato
    def ort(r, a, b): return np.mean([r["vals"][i] for i in range(a, b) if i in r["vals"]])
    ok = [r for r in runs if not temel[(r["model"], r["fold"])]]
    lines.append(f"Çökmeyen {len(ok)} koşu: epok 101-150 ort. {np.mean([ort(r, 100, 150) for r in ok]):.3f}; 201-250 ort. {np.mean([ort(r, 200, 250) for r in ok]):.3f}")
    for ad in ["M2", "M1", "Network A", "Network B", "Region-based MIL (F14)", "M8"]:
        x = [r for r in ok if r["model"] == ad]
        if x: lines.append(f"  {ad} (n={len(x)}): {np.mean([ort(r, 100, 150) for r in x]):.3f} -> {np.mean([ort(r, 200, 250) for r in x]):.3f}")
    # Fisher (keşifsel)
    def say(ad, rol=None):
        x = [r for r in runs if r["model"] == ad and (rol is None or r["rol"] == rol)]
        return sum(temel[(r["model"], r["fold"])] for r in x), len(x)
    pairs = [("Bölge tabanlı, dış kat: B vs MIL", say("Network B", "outer"), say("Region-based MIL (F14)", "outer")),
             ("Bölge tabanlı, tümü: B vs MIL", say("Network B"), say("Region-based MIL (F14)")),
             ("Softmax 3B, dış kat: M2 vs A", say("M2", "outer"), say("Network A", "outer")),
             ("Softmax 3B: M2 vs A tümü", say("M2"), say("Network A"))]
    for ad, (c1, n1), (c2, n2) in pairs:
        p2 = fisher_exact([[c1, n1 - c1], [c2, n2 - c2]]).pvalue; p1 = fisher_exact([[c1, n1 - c1], [c2, n2 - c2]], alternative="greater").pvalue
        lines.append(f"{ad}: {c1}/{n1} vs {c2}/{n2}; Fisher iki yönlü p {p2:.3f}, tek yönlü p {p1:.3f}")
    kaydet("C_egitim_kosulari.csv", pd.DataFrame([{k: v for k, v in r.items() if k != "vals"} | dict(son25=son25[(r["model"], r["fold"])], cokme=temel[(r["model"], r["fold"])]) for r in runs]))
    yaz("C. Eğitim günlükleri (post hoc; yaklaşık duvar saati, kontrollü ölçüm değil)", "\n".join("- " + s for s in lines))


# ------------------------------------------------------------------------------------------------------------------
# D. Maske tabanlı analizler (önbellekli)
# ------------------------------------------------------------------------------------------------------------------
def rd(f):
    import SimpleITK as sitk
    return sitk.GetArrayFromImage(sitk.ReadImage(f))


def kaynaklar():
    sp = json.load(open(os.path.join(BASE, "bolme", "splits_final.json")))
    is_ = []
    for k in range(5):
        for h in sp[k]["val"]:
            m = {"M1": f"{NR}/Dataset501_AMF/AMF_nnUNet__nnUNetPlans__2d/fold_{k}/validation/{h}.nii.gz",
                 "M2": f"{NR}/Dataset501_AMF/AMF_nnUNet__nnUNetPlans__3d_fullres/fold_{k}/validation/{h}.nii.gz",
                 "M8": f"{NR}/Dataset501_AMF/AMF_nnUNet__nnUNetResEncUNetMPlans__3d_fullres/fold_{k}/validation/{h}.nii.gz",
                 "M2-G": f"{D}/bes_kat/M2K/k{k}/{h}.nii.gz",
                 "A": f"{NR}/Dataset501_AMF/AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres/fold_{k}/validation/{h}.nii.gz",
                 "Fusion-G": f"{D}/bes_kat/{'F8R' if k == 0 else 'F8'}/k{k}/{h}.nii.gz",
                 "Consensus": f"{D}/bes_kat/{'F13UR' if k == 0 else 'F13U'}/k{k}/{h}.nii.gz",
                 "F13": f"{D}/bes_kat/{'F13R' if k == 0 else 'F13'}/k{k}/{h}.nii.gz",
                 "F14": f"{D}/bes_kat/F14/k{k}/{h}.nii.gz"}
            is_.append(("CV", k, h, f"{D}/nnUNet_raw/Dataset501_AMF/labelsTr/{h}.nii.gz", m))
    K = f"{D}/kilitli_test"
    for f in sorted(glob.glob(f"{K}/raw/Dataset501_AMF/labelsTr/hasta_*.nii.gz")):
        h = os.path.basename(f)[:-7]
        m = {"M1": f"{K}/tahmin/M1/{h}.nii.gz", "M2": f"{K}/tahmin/M2/{h}.nii.gz", "M8": f"{K}/tahmin/M8/{h}.nii.gz",
             "M2-G": f"{K}/M2K/{h}.nii.gz", "A": f"{K}/tahmin/F4/{h}.nii.gz", "Fusion-G": f"{K}/F13F/{h}.nii.gz",
             "Consensus": f"{K}/F13U/{h}.nii.gz", "F13": f"{K}/F13/{h}.nii.gz", "F14": f"{K}/F14/{h}.nii.gz"}
        is_.append(("Test", -1, h, f, m))
    return is_


def kapi(lab):
    """37_kapili_kat.py kuralı: her çene yarısında tahmin MF merkezi (yuvarlanmış) +-R küp; merkezler de döner."""
    keep = np.zeros(lab.shape, bool); n = lab.shape[0]; mfc = {}
    for t, (lo_, hi_) in enumerate(((0, n // 2), (n // 2, n))):
        idx = np.argwhere(lab[lo_:hi_] == 2)
        if len(idx) == 0: continue
        c = idx.mean(0) + np.array([lo_, 0, 0]); mfc[t] = c
        keep[tuple(slice(max(int(round(ci)) - R, 0), min(int(round(ci)) + R, s)) for ci, s in zip(c, lab.shape))] = True
    return keep, mfc


def bbox(*ms, pad=2):
    u = None
    for m in ms:
        if m.any():
            idx = np.nonzero(m); lo = np.array([i.min() for i in idx]); hi = np.array([i.max() for i in idx])
            u = (lo, hi) if u is None else (np.minimum(u[0], lo), np.maximum(u[1], hi))
    if u is None: return None
    sh = ms[0].shape
    return tuple(slice(max(l - pad, 0), min(h + pad + 1, s)) for l, h, s in zip(u[0], u[1], sh))


def surf(x): return x & ~ndi.binary_erosion(x, S26)


def dist_metrics(g, p):
    """05_degerlendir.py ile eşdeğer HD95/NSD (EDT yerine KD-ağacı; aynı Öklid en yakın yüzey uzaklığı)."""
    if not g.any() or not p.any(): return np.nan, (1.0 if not g.any() and not p.any() else 0.0)
    s = bbox(g, p, pad=3); g, p = g[s], p[s]
    pg, pp = np.argwhere(surf(g)), np.argwhere(surf(p))
    a = cKDTree(pp).query(pg)[0]; b = cKDTree(pg).query(pp)[0]
    return float(max(np.percentile(a, 95), np.percentile(b, 95))), float(((a <= TOL).sum() + (b <= TOL).sum()) / (len(a) + len(b)))


def dice(g, p):
    s = g.sum() + p.sum(); return 1.0 if s == 0 else 2.0 * (g & p).sum() / s


def eslesme(G1, P1, kume, k, h, yontem, keep_f13=None):
    """G1, P1: tam hacim bool AMF. GT ve tahmin bileşen tabloları."""
    s = bbox(G1, P1, pad=1); gr, pr = [], []; n = G1.shape[0]
    if s is None: return gr, pr
    g, p = G1[s], P1[s]; off = np.array([q.start for q in s])
    lg, ng = ndi.label(g, S26); lp, npr = ndi.label(p, S26)
    vg = np.bincount(lg.ravel(), minlength=ng + 1); vp = np.bincount(lp.ravel(), minlength=npr + 1)
    m = (lg > 0) & (lp > 0)
    pairs = {}
    if m.any():
        key = lg[m].astype(np.int64) * (npr + 1) + lp[m]; u, c = np.unique(key, return_counts=True)
        for kk, cc in zip(u, c): pairs[(int(kk // (npr + 1)), int(kk % (npr + 1)))] = int(cc)
    kf = keep_f13[s] if keep_f13 is not None else None
    cen = ndi.center_of_mass(np.ones_like(lg), lg, range(1, ng + 1)) if ng else []
    for i in range(1, ng + 1):
        ov = {j: c for (a, j), c in pairs.items() if a == i}
        mx = max(ov.values()) / vg[i] if ov else 0.0
        row = dict(kume=kume, kat=k, hasta=h, yontem=yontem, gt_id=i, hacim=int(vg[i]), taraf=int(cen[i - 1][0] + off[0] >= n // 2),
                   bulundu=bool(ov), bulundu_siki=bool(ov) and mx >= 0.1, maks_kaplama=mx, n_tahmin=len(ov))
        if kf is not None:
            ci = lg == i; row["kapi_ici_vox"] = int((ci & kf).sum())
        gr.append(row)
    for j in range(1, npr + 1):
        ov = {a: c for (a, jj), c in pairs.items() if jj == j}
        pr.append(dict(kume=kume, kat=k, hasta=h, yontem=yontem, p_id=j, hacim=int(vp[j]), ortusur=bool(ov), n_gt=len(ov),
                       siki_tp=any(c >= 0.1 * vg[a] for a, c in ov.items())))
    return gr, pr


def hasta_isle(arg):
    kume, k, h, gtf, m = arg
    G = rd(gtf); n = G.shape[0]; G1 = G == 1; G2 = G == 2
    gr, pr, hr, tr, geo = [], [], [], [], []
    # GT geometrisi: taraf başına GT MF merkezi, AMF için gereken yarı genişlik
    gmfc = {}
    for t, (lo_, hi_) in enumerate(((0, n // 2), (n // 2, n))):
        mi = np.argwhere(G2[lo_:hi_]); ai = np.argwhere(G1[lo_:hi_])
        if len(mi): gmfc[t] = mi.mean(0) + np.array([lo_, 0, 0])
        if len(ai):
            ai = ai + np.array([lo_, 0, 0])
            if t in gmfc:
                c = np.array([int(round(x)) for x in gmfc[t]]); d = ai - c
                req = np.max(np.maximum(-d, d + 1), axis=1)
                geo.append(dict(kume=kume, kat=k, hasta=h, taraf=t, amf_vox=len(ai), gerekli_maks=int(req.max()), kapsanan_48=int((req <= R).sum()), gt_mf=True))
            else:
                geo.append(dict(kume=kume, kat=k, hasta=h, taraf=t, amf_vox=len(ai), gerekli_maks=-1, kapsanan_48=0, gt_mf=False))
    # orta hat
    lab_sl = np.nonzero(G.reshape(n, -1).any(1))[0]; mid = n // 2
    lall, nall = ndi.label(G > 0, S26); kesen = 0
    if nall:
        for sl in ndi.find_objects(lall):
            if sl[0].start < mid <= sl[0].stop - 1: kesen += 1
    sol = lab_sl[lab_sl < mid]; sag = lab_sl[lab_sl >= mid]
    orta = dict(kume=kume, kat=k, hasta=h, n=n, mid=mid, kesen_bilesen=kesen,
                uzak_sol=int(mid - 1 - sol.max()) if len(sol) else -1, uzak_sag=int(sag.min() - mid) if len(sag) else -1,
                gt_mf_taraf=len(gmfc))
    keep_f13 = None; mfc_pred = {}
    for yon in ["Fusion-G", "M1", "M2", "M8", "M2-G", "A", "Consensus", "F13", "F14"]:
        P = rd(m[yon]); assert P.shape == G.shape, (h, yon)
        if yon == "Fusion-G":
            keep_f13, mfc_pred = kapi(P)
            for t in (0, 1):
                if t in gmfc:
                    geo.append(dict(kume=kume, kat=k, hasta=h, taraf=t, tip="mf_kayma", kayma=float(np.linalg.norm(mfc_pred[t] - gmfc[t])) if t in mfc_pred else np.nan))
        # taraf düzeyi: tahmin MF ve AMF var mı
        for t, (lo_, hi_) in enumerate(((0, n // 2), (n // 2, n))):
            tr.append(dict(kume=kume, kat=k, hasta=h, yontem=yon, taraf=t, gt_mf=t in gmfc, gt_amf=bool(G1[lo_:hi_].any()),
                           pred_mf=bool((P[lo_:hi_] == 2).any()), pred_amf=bool((P[lo_:hi_] == 1).any())))
        varyant = [(yon, P == 1)]
        if yon == "A":
            keep, _ = kapi(P); PA = P == 1; PG = PA & keep; varyant = [("A", PA), ("A-G", PG)]
            for ad, P1 in varyant:
                hd, nsd = dist_metrics(G1, P1)
                hr.append(dict(kume=kume, kat=k, hasta=h, yontem=ad, amf_dice=dice(G1, P1), amf_hd95=hd, amf_nsd=nsd,
                               mf_dice=dice(G2, P == 2), amf_pred_vox=int(P1.sum())))
                for t, (lo_, hi_) in enumerate(((0, n // 2), (n // 2, n))):
                    tr.append(dict(kume=kume, kat=k, hasta=h, yontem=ad + "_amf", taraf=t, gt_mf=t in gmfc, gt_amf=bool(G1[lo_:hi_].any()),
                                   pred_mf=bool((P[lo_:hi_] == 2).any()), pred_amf=bool(P1[lo_:hi_].any())))
        for ad, P1 in varyant:
            a, b = eslesme(G1, P1, kume, k, h, ad, keep_f13 if ad == "F13" else None); gr += a; pr += b
        del P
    return gr, pr, hr, tr, geo, orta


def bolum_D(yeniden=False):
    fn = {x: os.path.join(O, f"D_maske_{x}.csv") for x in ("gt_bilesen", "tahmin_bilesen", "hasta_A", "taraf", "geometri", "orta_hat")}
    if yeniden or not all(os.path.exists(f) for f in fn.values()):
        isler = kaynaklar()
        with Pool(6) as pool: res = pool.map(hasta_isle, isler, chunksize=1)
        pd.DataFrame([r for x in res for r in x[0]]).to_csv(fn["gt_bilesen"], index=False)
        pd.DataFrame([r for x in res for r in x[1]]).to_csv(fn["tahmin_bilesen"], index=False)
        pd.DataFrame([r for x in res for r in x[2]]).to_csv(fn["hasta_A"], index=False)
        pd.DataFrame([r for x in res for r in x[3]]).to_csv(fn["taraf"], index=False)
        pd.DataFrame([r for x in res for r in x[4]]).to_csv(fn["geometri"], index=False)
        pd.DataFrame([x[5] for x in res]).to_csv(fn["orta_hat"], index=False)
    Gc = pd.read_csv(fn["gt_bilesen"]); Pc = pd.read_csv(fn["tahmin_bilesen"]); HA = pd.read_csv(fn["hasta_A"])
    Tr = pd.read_csv(fn["taraf"]); Geo = pd.read_csv(fn["geometri"]); Orta = pd.read_csv(fn["orta_hat"])
    lines = []
    # denetim: ön kayıtlı ölçütle bulunan/YP sayıları kayıtlı CSV'lerle aynı mı
    ref = {"M1": "M1", "M2": "M2", "M8": "M8", "M2-G": "M2K", "A-G": "F4K", "Fusion-G": "F8", "Consensus": "F13U", "F13": "F13", "F14": "F14"}
    reft = {"M1": "M1", "M2": "M2", "M8": "M8", "M2-G": "M2K", "Fusion-G": "F13F", "Consensus": "F13U", "F13": "F13", "F14": "F14"}
    uyum = []
    for kume, sozluk, f in (("CV", ref, cv), ("Test", reft, kt)):
        for ad, mm in sozluk.items():
            d = f(mm); g = Gc[(Gc.kume == kume) & (Gc.yontem == ad)]; p = Pc[(Pc.kume == kume) & (Pc.yontem == ad)]
            b = int(g.bulundu.sum()); y = int((~p.ortusur).sum())
            uyum.append(f"{kume} {ad}: maske {b}/{len(g)} YP {y} | CSV {int(d.amf_bulunan_bilesen.sum())}/{int(d.amf_gt_bilesen.sum())} YP {int(d.amf_yp_bilesen.sum())}"
                        + ("" if (b == d.amf_bulunan_bilesen.sum() and y == d.amf_yp_bilesen.sum() and len(g) == d.amf_gt_bilesen.sum()) else "  <-- FARK"))
    lines.append("Denetim (ön kayıtlı ölçüt, maske vs kayıtlı CSV):\n  " + "\n  ".join(uyum))

    # MAJ-3a: network A kapısız ve kapılı ölçütler
    ar = []
    for kume in ("CV", "Test"):
        for ad in ("A", "A-G"):
            x = HA[(HA.kume == kume) & (HA.yontem == ad)]; g = Gc[(Gc.kume == kume) & (Gc.yontem == ad)]; p = Pc[(Pc.kume == kume) & (Pc.yontem == ad)]
            t = Tr[(Tr.kume == kume) & (Tr.yontem == ad + "_amf")]
            b, G_, y = int(g.bulundu.sum()), len(g), int((~p.ortusur).sum())
            ar.append(dict(kume=kume, yontem=ad, n=len(x), dice=x.amf_dice.mean(), dice_ss=x.amf_dice.std(), nsd=x.amf_nsd.mean(),
                           hd95_medyan=x.amf_hd95.median(), hd95_n=int(x.amf_hd95.notna().sum()), bulunan=b, gt=G_, duy=b / G_, yp=y, yp_hasta=y / len(x),
                           f1=2 * b / (b + y + G_), taraf_duy=f"{int((t.gt_amf & t.pred_amf).sum())}/{int(t.gt_amf.sum())}",
                           taraf_ozg=f"{int((~t.gt_amf & ~t.pred_amf).sum())}/{int((~t.gt_amf).sum())}", mf_dice=x.mf_dice.mean()))
    A_ = kaydet("D_networkA.csv", pd.DataFrame(ar))
    lines.append("Network A kapısız/kapılı:\n" + A_.round(3).to_string(index=False))
    # A-G CV denetimi: kayıtlı F4K ile hasta bazında aynı mı
    f4k = cv("F4K"); x = HA[(HA.kume == "CV") & (HA.yontem == "A-G")].set_index("hasta").loc[f4k.index]
    lines.append(f"A-G (CV) kayıtlı F4K ile en büyük hasta bazlı AMF Dice farkı: {np.abs(x.amf_dice.values - f4k.amf_dice.values).max():.2e}")
    # F13 vs A-G (test), F13 vs A (post hoc) için hasta tabloları
    def hA(kume, ad):
        x = HA[(HA.kume == kume) & (HA.yontem == ad)].set_index("hasta").sort_index()
        g = Gc[(Gc.kume == kume) & (Gc.yontem == ad)].groupby("hasta"); p = Pc[(Pc.kume == kume) & (Pc.yontem == ad)].groupby("hasta")
        x["amf_gt_bilesen"] = g.size().reindex(x.index, fill_value=0); x["amf_bulunan_bilesen"] = g.bulundu.sum().reindex(x.index, fill_value=0)
        x["amf_yp_bilesen"] = p.ortusur.apply(lambda s: int((~s).sum())).reindex(x.index, fill_value=0)
        return x
    kk = [karsilastir(kt("F13"), hA("Test", "A-G"), "F13 vs A-G", "Test, 10")]
    kaydet("D_karsilastirma_F13_AG_test.csv", pd.DataFrame(kk))
    lines.append("Eşleşmiş (post hoc): " + fmt_k(kk[0]))

    # MAJ-7a: sıkı eşleştirme + bire bir
    sr = []
    for kume in ("CV", "Test"):
        for ad in ["M1", "M2", "M8", "M2-G", "A-G", "Fusion-G", "Consensus", "F13", "F14"]:
            g = Gc[(Gc.kume == kume) & (Gc.yontem == ad)]; p = Pc[(Pc.kume == kume) & (Pc.yontem == ad)]; G_ = len(g)
            b, y = int(g.bulundu.sum()), int((~p.ortusur).sum()); bs, ys = int(g.bulundu_siki.sum()), int((~p.siki_tp).sum())
            fb = g[g.bulundu]
            sr.append(dict(kume=kume, yontem=ad, gt=G_, bulunan=b, yp=y, f1=2 * b / (b + y + G_), bulunan_siki=bs, yp_siki=ys, f1_siki=2 * bs / (bs + ys + G_),
                           tahmin_bilesen=len(p), cok_gt_tahmin=int((p.n_gt > 1).sum()), cok_tahmin_gt=int((g.n_tahmin > 1).sum()),
                           kesinlik_k=int(p.ortusur.sum()), kesinlik=p.ortusur.mean() if len(p) else np.nan,
                           kes_alt=binomtest(int(p.ortusur.sum()), len(p)).proportion_ci(method="exact").low if len(p) else np.nan,
                           kes_ust=binomtest(int(p.ortusur.sum()), len(p)).proportion_ci(method="exact").high if len(p) else np.nan,
                           min_kaplama_bulunan=fb.maks_kaplama.min() if len(fb) else np.nan, medyan_kaplama_bulunan=fb.maks_kaplama.median() if len(fb) else np.nan))
    Sk = kaydet("D_siki_eslesme_kesinlik.csv", pd.DataFrame(sr))
    lines.append("Sıkı eşleştirme (>=%10), bire bir, kesinlik:\n" + Sk.round(3).to_string(index=False))

    # MIN-17: boyut dilimleri
    br = []
    for ad in ["M1", "M2", "M8", "M2-G", "A-G", "Fusion-G", "Consensus", "F13", "F14"]:
        row = dict(yontem=ad)
        for kume in ("CV", "Test", "Tümü"):
            g = Gc[(Gc.yontem == ad) & ((Gc.kume == kume) if kume != "Tümü" else True)]
            for etk, msk in (("<=50", g.hacim <= 50), ("51-150", (g.hacim > 50) & (g.hacim <= 150)), (">150", g.hacim > 150)):
                row[f"{kume} {etk}"] = f"{int(g[msk].bulundu.sum())}/{int(msk.sum())}"
        br.append(row)
    Bd = kaydet("D_boyut_dilimleri.csv", pd.DataFrame(br))
    lines.append("Boyut dilimleri (ön kayıtlı ölçütle bulunan/GT):\n" + Bd.to_string(index=False))

    # Kapı ve MF denetimleri
    gg = Geo[Geo.get("tip").isna()] if "tip" in Geo else Geo
    gg = gg[gg.gt_mf == True]
    bt = pd.read_csv(os.path.join(BASE, "bolme", "bolme_tablosu.csv")).set_index("hasta")
    kr = []
    dev = gg[gg.kume == "CV"]
    for k in range(5):
        x = dev[dev.kat != k]
        kr.append(dict(dis_kat=k, taraf=len(x), tam_kapsanan=int((x.gerekli_maks <= R).sum()), vox=int(x.amf_vox.sum()), kaps_vox=int(x.kapsanan_48.sum()),
                       oran=x.kapsanan_48.sum() / x.amf_vox.sum(), maks=int(x.gerekli_maks.max()), ikinci=int(np.sort(x.gerekli_maks.values)[-2]),
                       kapsanmayan=";".join(f"{r.hasta}:{r.amf_vox - r.kapsanan_48}/{r.amf_vox}" for r in x[x.gerekli_maks > R].itertuples())))
    Kp = kaydet("D_kapi_kat_kapsama.csv", pd.DataFrame(kr))
    lines.append("GT tabanlı kapı kapsaması (her dış katın eğitim hastaları, R=48):\n" + Kp.round(4).to_string(index=False))
    w = gg[gg.hasta.map(lambda h: bt.loc[h, "fov_farkli"] == 1)]
    lines.append(f"Geniş FOV hastaları (GT MF'ye göre): {len(w)} AMF'li taraf, tam kapsanan {int((w.gerekli_maks <= R).sum())}, gereken en büyük yarı genişlik {int(w.gerekli_maks.max())}; "
                 f"geniş FOV medyan gereken {w.gerekli_maks.median():.0f}, standart FOV medyan {gg[~gg.index.isin(w.index)].gerekli_maks.median():.0f}")
    nomf = Geo[(Geo.gt_mf == False)] if "gt_mf" in Geo else pd.DataFrame()
    lines.append(f"GT MF'siz AMF'li taraf: {len(nomf)}")
    # tahmin tabanlı kapı (F13): GT AMF voksel/bileşen kapsaması
    f13 = Gc[Gc.yontem == "F13"]
    for kume in ("CV", "Test"):
        x = f13[f13.kume == kume]
        disari = x[x.kapi_ici_vox == 0]
        lines.append(f"F13 kapısı ({kume}): GT AMF voksel {int(x.kapi_ici_vox.sum())}/{int(x.hacim.sum())} ({x.kapi_ici_vox.sum() / x.hacim.sum():.3f}); "
                     f"bileşen tamamen içeride {int((x.kapi_ici_vox == x.hacim).sum())}/{len(x)}, en az kısmen içeride {int((x.kapi_ici_vox > 0).sum())}, tamamen dışarıda {len(disari)}: "
                     + ", ".join(f"{r.hasta}#{r.gt_id} ({r.hacim} vox)" for r in disari.itertuples()))
        wf = x[x.hasta.map(lambda h: bt.loc[h, "fov_farkli"] == 1)]
        lines.append(f"  geniş FOV: bileşen en az kısmen içeride {int((wf.kapi_ici_vox > 0).sum())}/{len(wf)}; tamamen içeride {int((wf.kapi_ici_vox == wf.hacim).sum())}")
        if kume == "Test":
            for h in ("hasta_002", "hasta_047"):
                y = x[x.hasta == h]
                lines.append(f"  {h}: GT bileşen hacimleri {sorted(y.hacim.tolist())}, kapı içinde (kısmen/tam) {int((y.kapi_ici_vox > 0).sum())}/{int((y.kapi_ici_vox == y.hacim).sum())} / {len(y)}, taraf {sorted(set(y.taraf))}")
    mk = Geo[Geo.get("tip") == "mf_kayma"] if "tip" in Geo else pd.DataFrame()
    for kume in ("CV", "Test"):
        x = mk[mk.kume == kume]
        big = x[x.kayma > 48]
        lines.append(f"MF merkez kayması (Fusion-G MF vs GT MF, {kume}, {len(x)} taraf): medyan {x.kayma.median():.1f}, >24 vox {int((x.kayma > 24).sum())}, >48 vox {len(big)} "
                     f"({', '.join(f'{r.hasta} {r.kayma:.1f}' for r in big.itertuples())}), en büyük {x.kayma.max():.1f}; tahmin MF yok {int(x.kayma.isna().sum())}")
        wf = x[x.hasta.map(lambda h: bt.loc[h, "fov_farkli"] == 1)]
        lines.append(f"  >48 geniş FOV {int((wf.kayma > 48).sum())}/{len(wf)}, standart {int((x[~x.index.isin(wf.index)].kayma > 48).sum())}/{len(x) - len(wf)}")
    # MF tahmini var mı (GT MF'li taraflarda)
    for kume in ("CV", "Test"):
        s = []
        for yon in ["F13", "M1", "M2", "M8", "A"]:
            x = Tr[(Tr.kume == kume) & (Tr.yontem == yon) & (Tr.gt_mf == True)]
            s.append(f"{yon} {int(x.pred_mf.sum())}/{len(x)}")
        lines.append(f"GT MF'li taraflarda tahmin MF ({kume}): " + ", ".join(s))
    # tek taraflı MF'li hasta
    tek = Orta[Orta.gt_mf_taraf < 2]
    for h in tek.hasta:
        x = Tr[(Tr.hasta == h) & (Tr.gt_mf == False)]
        lines.append(f"Tek taraflı GT MF: {h} (kat {int(tek[tek.hasta == h].kat.iloc[0])}); etiketsiz tarafta tahmin MF: "
                     + ", ".join(f"{r.yontem} {r.pred_mf}" for r in x.itertuples() if not r.yontem.endswith("_amf"))
                     + f"; F13 o tarafta AMF: {bool(x[x.yontem == 'F13'].pred_amf.any())}; GT AMF o tarafta: {bool(x.gt_amf.any())}")
    # orta hat
    uz = np.minimum(Orta.uzak_sol.where(Orta.uzak_sol >= 0, 10 ** 6), Orta.uzak_sag.where(Orta.uzak_sag >= 0, 10 ** 6))
    lines.append(f"Orta hat: orta kesiti kesen bileşen sayısı toplam {int(Orta.kesen_bilesen.sum())} ({len(Orta)} hasta); etiketli en yakın kesitin orta hatta uzaklığı "
                 f"(boş kesit sayısı) en küçük {int(uz.min())}, medyan {uz.median():.1f}")
    yaz("D. Maske tabanlı analizler (post hoc; GT yalnız tanı amaçlı)", "\n".join("- " + s for s in lines))


# ------------------------------------------------------------------------------------------------------------------
# E. Ek tablo S1 ve S2
# ------------------------------------------------------------------------------------------------------------------
def bolum_E():
    def oz(f):
        d = pd.read_csv(os.path.join(S, f))
        return dict(n=len(d), dice=d.amf_dice.mean(), bulunan=int(d.amf_bulunan_bilesen.sum()), gt=int(d.amf_gt_bilesen.sum()),
                    yp_hasta=d.amf_yp_bilesen.mean(), f1=f1(d), mf_dice=d.mf_dice.mean())
    s1 = [dict(kod=k, ad=a, **oz(f"{k}_kat0_hasta.csv")) for k, a in
          (("M1", "nnU-Net 2D"), ("M2", "nnU-Net 3D full resolution"), ("M8", "nnU-Net ResEnc-M"), ("M3", "2D U-Net, ResNet-34 encoder (ImageNet)"),
           ("M4", "2.5D U-Net, ResNet-34 encoder, 5 slices"), ("M6", "SwinUNETR"))]
    T1 = kaydet("E_tablo_S1.csv", pd.DataFrame(s1))
    s2 = [dict(kod=k, dosya=f, **oz(f"{f}_hasta.csv")) for k, f in
          (("P-son", "Pson_kat0"), ("P0", "P0_kat0"), ("P1", "P1_kat0"), ("F1", "F1K_kat0"), ("F1 raw", "F1_kat0"), ("F2", "F2K_kat0"),
           ("F3", "F3K_kat0"), ("F4", "F4K_kat0"), ("F5", "F5K_kat0"), ("F6", "F6_kat0"), ("F7", "F7_kat0"), ("F8", "F8_kat0"), ("F9", "F9_kat0"),
           ("F10", "F10T_kat0"), ("F11", "F11_kat0"), ("F12", "F12_kat0"), ("F13", "F13_kat0"))]
    T2 = kaydet("E_tablo_S2.csv", pd.DataFrame(s2))
    yaz("E. Ek tablo S1 (kat 0 referans mimarileri) ve S2 (kat 0 keşif adayları)", T1.round(3).to_string(index=False) + "\n\n" + T2.round(3).to_string(index=False))


if __name__ == "__main__":
    yeniden = "--maske-yeniden" in sys.argv
    sec = [a for a in sys.argv[1:] if not a.startswith("--")] or ["A", "B", "C", "D", "E"]
    for s_ in sec:
        {"A": bolum_A, "B": bolum_B, "C": bolum_C, "D": lambda: bolum_D(yeniden), "E": bolum_E}[s_]()
    ad = "ozet.md" if len(sec) == 5 else f"ozet_{''.join(sec)}.md"
    with open(os.path.join(O, ad), "w", encoding="utf-8") as f:
        f.write("# Hakem ek analizleri (50_hakem_ek_analizler.py çıktısı; post hoc, ön kayıtlı değil)\n" + "".join(OZET))
