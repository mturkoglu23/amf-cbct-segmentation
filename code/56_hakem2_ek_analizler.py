"""56_hakem2_ek_analizler.py: Hakem turu 2 için ek analizler (tümü POST HOC; SALT OKUMA).
Yeni eğitim ve yeni nnU-Net çıkarımı YOK. Kaynak dosyalar değiştirilmez. Çıktı yalnız sonuclar/makale/hakem2_ek/.
Bootstrap kuralı (43_nihai_analiz.py / 50_hakem_ek_analizler.py ile aynı): 10.000 hasta düzeyinde eşleşmiş yeniden örnekleme,
her karşılaştırma için np.random.default_rng(0), yüzdelik %95 GA.

Bölümler
 A  Eşleşmiş karşılaştırmalar (F13 vs M2-G, M2, A-G, M1) ve F13 bileşen F1: kat 0 ile katlar 1-4 (MAJ-1, MAJ-2c)
 B  Ortak hastalarda (iki yöntemde de boş olmayan AMF tahmini) HD95 medyanları (MIN-7)
 C  Eğitim günlüklerinden geçici/kalıcı AMF çöküş aralıkları ve çöküş sayımları (MAJ-4)
 D  Kilitli test çıkarımının yaklaşık duvar saati süresi, çıktı dosyası zaman damgalarından (MIN-8)
 E  Fig. 6 denetimleri: test F13-M2 farkları, medyan, geniş FOV, dilim kalınlıkları, karşı taraf MF (MIN-1)
 F  Kapı merkezi kayması ve dışlanan bileşenler (MIN-6)
 G  Fig. 5 için kullanılan değerler (MIN-4)
"""
import os, re, glob, importlib.util
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from scipy import ndimage as ndi

KOD = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(KOD)
S = os.path.join(BASE, "sonuclar"); O = os.path.join(S, "makale", "hakem2_ek"); os.makedirs(O, exist_ok=True)
HE = os.path.join(S, "makale", "hakem_ek")
NN = "D:/amf_deneyler/nnUNet_results"; KT = "D:/amf_deneyler/kilitli_test"
B = 10000
OZET = []


def yaz(baslik, metin):
    OZET.append(f"## {baslik}\n\n{metin}\n"); print(f"\n== {baslik} ==\n{metin}")


def kaydet(ad, df):
    df.to_csv(os.path.join(O, ad), index=False); return df


def oku(m, k):
    f = "F13UR_kat0_hasta.csv" if (m == "F13U" and k == 0) else f"{m}_kat{k}_hasta.csv"
    return pd.read_csv(os.path.join(S, f)).assign(kat=k)


def cv(m, ks=range(5)):
    return pd.concat([oku(m, k) for k in ks]).set_index("hasta").sort_index()


def kt(m):
    return pd.read_csv(os.path.join(S, f"KT_{m}_hasta.csv")).set_index("hasta").sort_index()


def sayim(d):
    return int(d.amf_bulunan_bilesen.sum()), int(d.amf_yp_bilesen.sum()), int(d.amf_gt_bilesen.sum())


def f1(d):
    b, y, g = sayim(d); return 2 * b / (b + y + g)


def boot(a, b):
    rng = np.random.default_rng(0); n = len(a); dd, ff = [], []
    kol = ["amf_dice", "amf_gt_bilesen", "amf_bulunan_bilesen", "amf_yp_bilesen"]; A, Bm = a[kol].values, b[kol].values
    def F(X): return 2 * X[:, 2].sum() / (X[:, 2].sum() + X[:, 3].sum() + X[:, 1].sum())
    for _ in range(B):
        i = rng.integers(0, n, n); dd.append(A[i, 0].mean() - Bm[i, 0].mean()); ff.append(F(A[i]) - F(Bm[i]))
    return np.percentile(dd, [2.5, 97.5]), np.percentile(ff, [2.5, 97.5])


def karsilastir(a, b, etiket, kume):
    b = b.loc[a.index]; gd, gf = boot(a, b); ba, ya, g = sayim(a); bb, yb, _ = sayim(b)
    return dict(kume=kume, karsilastirma=etiket, n=len(a), dice_a=a.amf_dice.mean(), dice_b=b.amf_dice.mean(),
                dice_fark=a.amf_dice.mean() - b.amf_dice.mean(), dice_ga_alt=gd[0], dice_ga_ust=gd[1],
                f1_a=f1(a), f1_b=f1(b), bulunan_a=ba, yp_a=ya, bulunan_b=bb, yp_b=yb, gt=g,
                f1_fark=f1(a) - f1(b), f1_ga_alt=gf[0], f1_ga_ust=gf[1],
                iyi=int((a.amf_dice > b.amf_dice).sum()), kotu=int((a.amf_dice < b.amf_dice).sum()),
                esit=int((a.amf_dice == b.amf_dice).sum()), p_wilcoxon=wilcoxon(a.amf_dice, b.amf_dice).pvalue)


# ---------------------------------------------------------------- A
def bolum_A():
    rows = []
    rows.append(karsilastir(cv("F13"), cv("M2K"), "F13 vs M2-G", "CV, 40"))
    rows.append(karsilastir(cv("F13", (0, 2, 3, 4)), cv("M2K", (0, 2, 3, 4)), "F13 vs M2-G", "CV, kat 0,2,3,4"))
    rows.append(karsilastir(cv("F13", (0, 2, 3, 4)), cv("M2", (0, 2, 3, 4)), "F13 vs M2", "CV, kat 0,2,3,4"))
    rows.append(karsilastir(cv("F13"), cv("F4K"), "F13 vs A-G", "CV, 40"))
    rows.append(karsilastir(cv("F13", (0, 1, 3, 4)), cv("M1", (0, 1, 3, 4)), "F13 vs M1", "CV, kat 0,1,3,4"))
    rows.append(karsilastir(kt("F13"), kt("M2"), "F13 vs M2", "Test, 10"))
    rows.append(karsilastir(kt("F13"), kt("M2K"), "F13 vs M2-G", "Test, 10"))
    K = kaydet("A_karsilastirmalar.csv", pd.DataFrame(rows))
    yaz("A1. Eşleşmiş karşılaştırmalar (post hoc; her biri default_rng(0), 10.000)", K.round(3).to_string(index=False))
    # F13 bileşen F1: kat 0 ve katlar 1-4 (MAJ-2c)
    r = []
    for ad, ks in (("kat 0", (0,)), ("katlar 1-4", (1, 2, 3, 4)), ("katlar 0-4", range(5))):
        d = cv("F13", ks); b, y, g = sayim(d); r.append(dict(kapsam=ad, n=len(d), bulunan=b, yp=y, gt=g, bilesen_f1=f1(d), amf_dice=d.amf_dice.mean()))
    F = kaydet("A_F13_kat0_ve_kat1_4.csv", pd.DataFrame(r))
    yaz("A2. F13 bileşen F1: seçim katı (kat 0) ve katlar 1-4 havuzu", F.round(3).to_string(index=False))
    # test: M2-G özet
    t = []
    for m, ad in (("M2", "M2"), ("M2K", "M2-G"), ("F13", "F13")):
        d = kt(m); b, y, g = sayim(d); t.append(dict(yontem=ad, amf_dice=d.amf_dice.mean(), bulunan=b, yp=y, gt=g, bilesen_f1=f1(d)))
    T = kaydet("A_test_ozet.csv", pd.DataFrame(t))
    yaz("A3. Kilitli test: M2, M2-G, F13 özet", T.round(3).to_string(index=False))


# ---------------------------------------------------------------- B
def bolum_B():
    rows = []
    def ortak(a, b, ad_a, ad_b, kume):
        b = b.loc[a.index]; ok = a.amf_hd95.notna() & b.amf_hd95.notna()
        rows.append(dict(kume=kume, a=ad_a, b=ad_b, n_a=int(a.amf_hd95.notna().sum()), n_b=int(b.amf_hd95.notna().sum()),
                         medyan_a_tum=a.amf_hd95.median(), medyan_b_tum=b.amf_hd95.median(), ortak_n=int(ok.sum()),
                         medyan_a_ortak=a.amf_hd95[ok].median(), medyan_b_ortak=b.amf_hd95[ok].median()))
    for x, y, ax, ay in (("M2", "M1", "M2", "M1"), ("M2", "M2K", "M2", "M2-G"), ("F13", "M2", "F13", "M2"), ("F13", "M2K", "F13", "M2-G"), ("F13", "M1", "F13", "M1")):
        ortak(cv(x), cv(y), ax, ay, "CV")
    for x, y, ax, ay in (("F13", "M2", "F13", "M2"), ("F13", "M2K", "F13", "M2-G"), ("M2", "M2K", "M2", "M2-G")):
        ortak(kt(x), kt(y), ax, ay, "Test")
    H = kaydet("B_hd95_ortak_hasta.csv", pd.DataFrame(rows))
    yaz("B. Ortak hastalarda AMF HD95 medyanı (voksel; post hoc)", H.round(1).to_string(index=False))


# ---------------------------------------------------------------- C
def egri(fd, idx=0):
    vals = {}
    for lg in sorted(glob.glob(f"{fd}/training_log_*.txt")):
        ep = None
        for line in open(lg, encoding="utf-8", errors="ignore"):
            m = re.search(r"Epoch (\d+)", line)
            if m: ep = int(m.group(1))
            m = re.search(r"Pseudo dice (\[.*\])", line)
            if m and ep is not None: vals[ep] = [float(x) for x in re.findall(r"float32\(([^)]+)\)", m.group(1))][idx]
    e = sorted(vals); return np.array(e), np.array([vals[k] for k in e])


def bolum_C():
    ag = [("M1", "Dataset501_AMF/AMF_nnUNet__nnUNetPlans__2d", 0), ("M2", "Dataset501_AMF/AMF_nnUNet__nnUNetPlans__3d_fullres", 0),
          ("M8", "Dataset501_AMF/AMF_nnUNet__nnUNetResEncUNetMPlans__3d_fullres", 0), ("Network B", "Dataset505_AMFFK/AMF_nnUNet__nnUNetPlans__3d_fullres", 1),
          ("Network A", "Dataset501_AMF/AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres", 0)]
    rows = []
    for ad, yol, idx in ag:
        for k in range(5):
            e, v = egri(f"{NN}/{yol}/fold_{k}", idx)
            if len(v) == 0: rows.append(dict(ag=ad, kat=k, epok=0)); continue
            sifir = (v < 0.01) & (e >= 30); aralik = []; bas = None
            for i, s in enumerate(sifir):
                if s and bas is None: bas = e[i]
                if (not s) and bas is not None: aralik.append((int(bas), int(e[i - 1]))); bas = None
            if bas is not None: aralik.append((int(bas), int(e[-1])))
            rows.append(dict(ag=ad, kat=k, epok=len(v), amf_max=v.max(), son25_ort=v[-25:].mean(), cokme=bool(v[-25:].mean() < 0.01),
                             sifir_araliklari="; ".join(f"{a}-{b} ({b - a + 1} epok)" for a, b in aralik),
                             gecici=bool(len(aralik) > 0 and v[-25:].mean() >= 0.01)))
    C = kaydet("C_gecici_cokus.csv", pd.DataFrame(rows))
    yaz("C1. Dış kat koşularında AMF sözde-Dice < 0,01 aralıkları (0 tabanlı günlük epok indeksi; ilk 30 epok hariç)", C.round(3).to_string(index=False))
    E = pd.read_csv(os.path.join(S, "makale", "egitim_kararliligi.csv")); E = E[E.tamam]
    t = E.groupby(["model", "mil", "rol"]).agg(kosu=("cokme", "size"), coken=("cokme", "sum")).reset_index()
    kaydet("C_cokus_sayim.csv", t)
    yaz("C2. Çöküş sayımları (egitim_kararliligi.csv, tamamlanan koşular)", t.to_string(index=False) +
        f"\n\nMIL'siz toplam: {int(E[~E.mil].cokme.sum())}/{int((~E.mil).sum())}; MIL'li toplam: {int(E[E.mil].cokme.sum())}/{int(E.mil.sum())}")


# ---------------------------------------------------------------- D
def bolum_D():
    rows = []
    for m, ad in (("M2", "M2"), ("F4", "Network A (olasılık kaydıyla)"), ("F1", "Network B (olasılık kaydıyla)"), ("M1", "M1"), ("M8", "M8")):
        d = f"{KT}/tahmin/{m}"; a = os.path.join(d, "predict_from_raw_data_args.json"); fs = sorted(glob.glob(f"{d}/hasta_*.nii.gz"))
        if not os.path.exists(a) or not fs: rows.append(dict(topluluk=ad, hacim=len(fs))); continue
        t0 = os.path.getmtime(a); ts = sorted((os.path.getmtime(f), os.path.basename(f)) for f in fs); ara = np.diff([t0] + [t for t, _ in ts]) / 60
        rows.append(dict(topluluk=ad, hacim=len(fs), toplam_dk=(ts[-1][0] - t0) / 60, hacim_basina_dk=(ts[-1][0] - t0) / 60 / len(fs),
                         medyan_ara_dk=float(np.median(ara)), en_uzun_ara_dk=float(ara.max()), en_uzun_hasta=ts[int(ara.argmax())][1].replace(".nii.gz", "")))
    D = pd.DataFrame(rows)
    ab = D[D.topluluk.str.startswith("Network")]
    if len(ab) == 2 and ab.toplam_dk.notna().all():
        D = pd.concat([D, pd.DataFrame([dict(topluluk="F13 ağları (A + B)", hacim=int(ab.hacim.iloc[0]), toplam_dk=ab.toplam_dk.sum(), hacim_basina_dk=ab.toplam_dk.sum() / ab.hacim.iloc[0])])])
    kaydet("D_cikarim_suresi.csv", D)
    yaz("D. Kilitli test çıkarımı: yaklaşık duvar saati (çıktı dosyası zaman damgaları; tek çalıştırma, kontrolsüz; model yükleme, ön işleme, dosya yazımı dahil)",
        D.round(1).to_string(index=False))


# ---------------------------------------------------------------- E
def bolum_E():
    bt = pd.read_csv(os.path.join(BASE, "bolme", "bolme_tablosu.csv")).set_index("hasta")
    a, b, g = kt("F13"), kt("M2"), kt("M2K"); d = (a.amf_dice - b.amf_dice.loc[a.index]).sort_values()
    T = pd.DataFrame(dict(hasta=d.index, f13=a.amf_dice.loc[d.index].values, m2=b.amf_dice.loc[d.index].values, fark=d.values,
                          m2_yp=b.amf_yp_bilesen.loc[d.index].values, gt_bilesen=a.amf_gt_bilesen.loc[d.index].values,
                          genis_fov=bt.loc[d.index, "fov_farkli"].values))
    kaydet("E_test_f13_m2_fark.csv", T)
    sp = importlib.util.spec_from_file_location("g54", os.path.join(KOD, "54_gorsel_sonuclar.py")); g54 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g54)
    dil = [(s[6], s[1], s[2], 2 * s[5] + 1) for s in g54.SATIR]
    met = T.round(4).to_string(index=False) + f"\n\nMedyan fark: {d.median():.4f}; en büyük fark: {d.index[-1]} ({d.iloc[-1]:.4f}); test kümesindeki geniş FOV hasta sayısı: {int(bt.loc[a.index, 'fov_farkli'].sum())}"
    met += "\nFig. 6 satırları (başlık, hasta, merkez z, izdüşüm kesit sayısı): " + "; ".join(f"{x[0]}: {x[1]}, z={x[2]}, {x[3]} kesit" for x in dil)
    for h in sorted({x[1] for x in dil}):
        met += f"\n  {h}: F13 Dice {a.amf_dice[h]:.3f}, M2 {b.amf_dice[h]:.3f}, fark {a.amf_dice[h] - b.amf_dice[h]:+.4f}, M2 YP {int(b.amf_yp_bilesen[h])}, F13 YP {int(a.amf_yp_bilesen[h])}, geniş FOV {int(bt.loc[h, 'fov_farkli'])}"
    yaz("E1. Test kümesi F13 − M2 AMF Dice farkları ve Fig. 6 vaka bilgisi", met)
    # E2: Case 1 karşı taraf satırı — maskelerden (salt okuma)
    try:
        import SimpleITK as sitk
        rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p)); S26 = np.ones((3, 3, 3), bool)
        vaka, h, z, (cy, cx), R, sb, _ = g54.SATIR[1]
        gt = rd(f"{KT}/raw/Dataset501_AMF/labelsTr/{h}.nii.gz"); P = {"M2": rd(f"{KT}/tahmin/M2/{h}.nii.gz"), "F13": rd(f"{KT}/F13/{h}.nii.gz")}
        zs = (z - sb, z + sb); ys = (max(cy - R, 0), cy + R); xs = (max(cx - R, 0), cx + R); orta = gt.shape[0] // 2; rows = []
        def bil(mask, ad, et):
            lp, n = ndi.label(mask, S26)
            for j, sl in enumerate(ndi.find_objects(lp), 1):
                c = lp[sl] == j; zz = np.argwhere(c) + [s.start for s in sl]; c0 = zz.mean(0)
                rows.append(dict(kaynak=ad, etiket=et, hacim=int(c.sum()), z_min=int(zz[:, 0].min()), z_max=int(zz[:, 0].max()), merkez_z=round(float(c0[0]), 1),
                                 karsi_taraf=bool((c0[0] < orta) == (z < orta)), dilimle_kesisir=bool(zz[:, 0].max() >= zs[0] and zz[:, 0].min() <= zs[1]),
                                 gorus_icinde=bool(((zz[:, 0] >= zs[0]) & (zz[:, 0] <= zs[1]) & (zz[:, 1] >= ys[0]) & (zz[:, 1] < ys[1]) & (zz[:, 2] >= xs[0]) & (zz[:, 2] < xs[1])).any()),
                                 gt_amf_ortusur=bool((gt[sl][c] == 1).any()) if et == "AMF" else None))
        bil(gt == 2, "Referans", "MF"); bil(gt == 1, "Referans", "AMF")
        for m, p in P.items(): bil(p == 2, m, "MF"); bil(p == 1, m, "AMF")
        M = kaydet("E_case1_bilesenler.csv", pd.DataFrame(rows))
        rm = M[(M.kaynak == "Referans") & (M.etiket == "MF") & M.karsi_taraf]
        met = f"{h}, satır 2: izdüşüm dilimi z {zs[0]}-{zs[1]} ({2 * sb + 1} kesit), kırpma y {ys[0]}-{ys[1]}, x {xs[0]}-{xs[1]}; orta kesit {orta}\n"
        met += f"Karşı taraf referans MF z aralığı: {', '.join(f'{int(r.z_min)}-{int(r.z_max)}' for r in rm.itertuples())}; dilimle kesişir: {bool(rm.dilimle_kesisir.any())}\n"
        met += M.to_string(index=False)
        yaz("E2. Case 1 (karşı taraf satırı): 26-bağlantılı bileşenler", met)
    except Exception as ex:  # maskeler okunamadıysa kaydet, sayı uydurma
        yaz("E2. Case 1 (karşı taraf satırı)", f"HESAPLANAMADI: {ex!r}")


# ---------------------------------------------------------------- F
def bolum_F():
    bt = pd.read_csv(os.path.join(BASE, "bolme", "bolme_tablosu.csv")).set_index("hasta")
    G = pd.read_csv(os.path.join(HE, "D_maske_geometri.csv")); K = G[G.tip == "mf_kayma"][["kume", "kat", "hasta", "taraf", "kayma"]].copy(); K["genis_fov"] = K.hasta.map(lambda h: int(bt.loc[h, "fov_farkli"]))
    A = G[G.tip != "mf_kayma"][["kume", "hasta", "taraf", "amf_vox", "gerekli_maks"]]
    K = K.merge(A, on=["kume", "hasta", "taraf"], how="left"); K["amf_pozitif_taraf"] = K.amf_vox.notna()
    b = K[K.kayma > 40].sort_values("kayma", ascending=False)[["kume", "kat", "hasta", "taraf", "kayma", "genis_fov", "amf_pozitif_taraf", "gerekli_maks"]]
    kaydet("F_mf_kayma_buyuk.csv", b)
    met = "MF merkez kayması > 40 voksel olan taraflar:\n" + b.round(1).to_string(index=False)
    for k in ("CV", "Test"):
        x = K[K.kume == k]; met += f"\n{k}: {len(x)} taraf, medyan {x.kayma.median():.1f}, en büyük {x.kayma.max():.1f}, > 48: {int((x.kayma > 48).sum())}"
    GB = pd.read_csv(os.path.join(HE, "D_maske_gt_bilesen.csv")); x = GB[GB.kapi_ici_vox.notna()]
    d = x[x.kapi_ici_vox == 0][["kume", "kat", "hasta", "yontem", "gt_id", "hacim", "taraf"]].copy(); d["genis_fov"] = d.hasta.map(lambda h: int(bt.loc[h, "fov_farkli"]))
    d = d.merge(K[["kume", "hasta", "taraf", "kayma", "gerekli_maks"]], on=["kume", "hasta", "taraf"], how="left")
    kaydet("F_kapi_disi_bilesenler.csv", d)
    for k in ("CV", "Test"):
        y = x[x.kume == k]; met += f"\n{k}: F13 kapısı içinde (en az kısmen) {int((y.kapi_ici_vox > 0).sum())}/{len(y)} GT bileşen"
    met += "\nKapı dışında kalan GT bileşenleri (kayma = o taraftaki MF merkez kayması; gerekli_maks = referans MF'ye göre gereken yarı genişlik):\n" + d.round(1).to_string(index=False)
    yaz("F. Kapı merkezi kayması ve dışlanan bileşenler (D_maske_geometri.csv, D_maske_gt_bilesen.csv)", met)


# ---------------------------------------------------------------- G
def bolum_G():
    T = pd.read_csv(os.path.join(S, "kilitli_test", "ozet.csv"), index_col=0); A = pd.read_csv(os.path.join(HE, "D_networkA.csv"))
    ag = A[(A.kume == "Test") & (A.yontem == "A-G")].iloc[0]
    r = [dict(yontem=m, bulunan=int(T.loc[k, "bulunan"]), yp=int(T.loc[k, "yp"]), kaynak="kilitli_test/ozet.csv") for m, k in (("M1", "M1"), ("M2", "M2"), ("M8", "M8"), ("M2-G", "M2K"), ("F13", "F13"))]
    r.insert(4, dict(yontem="A-G", bulunan=int(ag.bulunan), yp=int(ag.yp), kaynak="hakem_ek/D_networkA.csv"))
    P = pd.read_csv(os.path.join(HE, "A_karsilastirmalar.csv")); p = P[(P.kume == "Test, 10") & (P.karsilastirma == "F13 vs M2-G")].iloc[0]
    kaydet("G_fig5_degerler.csv", pd.DataFrame(r))
    yaz("G. Fig. 5 için okunan değerler", pd.DataFrame(r).to_string(index=False) +
        f"\nSağ panel post hoc satırı (hakem_ek/A_karsilastirmalar.csv): F13 vs M2-G, test: {p.dice_fark:+.3f} [{p.dice_ga_alt:.3f}; {p.dice_ga_ust:.3f}], p = {p.p_wilcoxon:.3f} (düzeltilmemiş)")


if __name__ == "__main__":
    for f in (bolum_A, bolum_B, bolum_C, bolum_D, bolum_E, bolum_F, bolum_G): f()
    open(os.path.join(O, "ozet_hakem2.md"), "w", encoding="utf-8").write("# Hakem turu 2 ek analizleri (post hoc; 56_hakem2_ek_analizler.py)\n\n" + "\n".join(OZET))
    print("\ntamam →", O)
