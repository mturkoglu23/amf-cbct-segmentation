"""58_duyarlilik_analiz.py: Kilitli test DUYARLILIK analizi (post hoc; PROTOKOL ön tanımı, hakem 2. tur MAJ-3).
- M2-4 (M2 kat 0,2,3,4) ham ve MF kapılı; F13-B3: F13 hattı, ağ B olasılıkları kat 0,1,2 topluluğundan (ağ A ve hakem kilitli testtekiyle aynı).
- Değerlendirme: 05_degerlendir.py (GT = kilitli test etiket kopyası). İstatistik: düzeltmesiz Wilcoxon + hasta düzeyinde bootstrap (10 000, rng 0, her karşılaştırma için yeni).
Çıktı: sonuclar/makale/duyarlilik/"""
import os, sys, subprocess, importlib.util
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier

KOD = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(KOD); S = os.path.join(BASE, "sonuclar")
O = os.path.join(S, "makale", "duyarlilik"); os.makedirs(O, exist_ok=True)
sp = importlib.util.spec_from_file_location("f13", os.path.join(KOD, "35_f13_kat.py")); f13 = importlib.util.module_from_spec(sp); sp.loader.exec_module(f13)
K = "D:/amf_deneyler/kilitli_test"; T = f"{K}/tahmin"; DY = f"{K}/duyarlilik"; f13.RAW = f"{K}/raw/Dataset501_AMF"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "nnUNet_raw": f"{K}/raw"}
HASTALAR = sorted(f[:-7] for f in os.listdir(f"{f13.RAW}/labelsTr") if f.endswith(".nii.gz"))


def degerlendir(m, d): subprocess.check_call([sys.executable, os.path.join(KOD, "05_degerlendir.py"), f"KT_{m}", d], env=ENV, cwd=KOD)


def kapili(src, out):
    import SimpleITK as sitk
    os.makedirs(out, exist_ok=True)
    for h in HASTALAR:
        im = sitk.ReadImage(f"{src}/{h}.nii.gz"); lab = sitk.GetArrayFromImage(im)
        keep, _ = f13.kapi(lab); b = lab.copy(); b[(b == 1) & ~keep] = 0; f13.yaz(b, im, out, h)
    return out


def hakem():
    tab = [os.path.join(S, "F13R_kat0_bilesenler_dogrulama.csv")] + [os.path.join(S, f"F13_kat{k}_bilesenler_dogrulama.csv") for k in range(1, 5)]
    D = pd.concat([pd.read_csv(f) for f in tab], ignore_index=True); U = D[D.uzlasi == 0]
    assert not set(D.hasta) & set(HASTALAR)
    return RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1).fit(U[f13.OZ].values, U.gercek.values)


def f13_hat(rf, b_dir, ad):
    cik = {"U": f"{DY}/{ad}U", "F": f"{DY}/{ad}"}; V = []
    for h in HASTALAR:
        r, ng, im, lab, keep, lp = f13.hasta(h, f"{T}/F4", b_dir)
        mf = np.where(lab == 2, 2, 0).astype(np.uint8); u = mf.copy(); f = mf.copy()
        for q in r:
            q["olasilik"] = 1.0 if q["uzlasi"] else float(rf.predict_proba(np.array([[q[o] for o in f13.OZ]]))[0, 1])
            q["kabul"] = int(q["uzlasi"] == 1 or q["olasilik"] >= f13.ESIK)
            if q["uzlasi"]: u[lp == q["bilesen"]] = 1
            if q["kabul"]: f[lp == q["bilesen"]] = 1
            V.append(q)
        f13.yaz(u, im, cik["U"], h); f13.yaz(f, im, cik["F"], h); print(ad, h, sum(q["kabul"] for q in r), "/", len(r), flush=True)
    pd.DataFrame(V).to_csv(os.path.join(O, f"{ad}_bilesenler.csv"), index=False)
    return cik


def F1(d): b, y, g = d.amf_bulunan_bilesen.sum(), d.amf_yp_bilesen.sum(), d.amf_gt_bilesen.sum(); return 2 * b / (b + y + g)


def kars(a, b, ad):
    b = b.loc[a.index]; rng = np.random.default_rng(0); n = len(a); dd, ff = [], []
    for _ in range(10000):
        i = rng.integers(0, n, n); dd.append(a.amf_dice.values[i].mean() - b.amf_dice.values[i].mean()); ff.append(F1(a.iloc[i]) - F1(b.iloc[i]))
    dif = a.amf_dice - b.amf_dice
    p = 1.0 if np.allclose(dif, 0) else wilcoxon(a.amf_dice, b.amf_dice).pvalue
    return dict(karsilastirma=ad, dice_fark=dif.mean(), dice_ga_alt=np.percentile(dd, 2.5), dice_ga_ust=np.percentile(dd, 97.5),
                f1_fark=F1(a) - F1(b), f1_ga_alt=np.percentile(ff, 2.5), f1_ga_ust=np.percentile(ff, 97.5),
                iyi=int((dif > 0).sum()), kotu=int((dif < 0).sum()), p_duzeltmesiz=p)


def main():
    degerlendir("M2_4kat", f"{DY}/M2_4kat"); degerlendir("M2_4katK", kapili(f"{DY}/M2_4kat", f"{DY}/M2_4katK"))
    cik = f13_hat(hakem(), f"{DY}/F1_3kat", "F13B3"); degerlendir("F13B3", cik["F"]); degerlendir("F13B3U", cik["U"])
    R = {m: pd.read_csv(os.path.join(S, f"KT_{m}_hasta.csv")).set_index("hasta").sort_index() for m in ("F13", "M2", "M2K", "M2_4kat", "M2_4katK", "F13B3", "F13B3U")}
    oz = pd.DataFrame({m: dict(amf_dice=d.amf_dice.mean(), amf_dice_sd=d.amf_dice.std(), bulunan=int(d.amf_bulunan_bilesen.sum()), gt=int(d.amf_gt_bilesen.sum()),
                               yp=int(d.amf_yp_bilesen.sum()), bilesen_f1=F1(d), mf_dice=d.mf_dice.mean()) for m, d in R.items()}).T
    oz.to_csv(os.path.join(O, "ozet.csv")); print(oz.round(3).to_string())
    K2 = pd.DataFrame([kars(R["F13"], R["M2_4kat"], "F13 vs M2-4"), kars(R["F13"], R["M2_4katK"], "F13 vs M2-4-G"),
                       kars(R["F13B3"], R["M2_4kat"], "F13-B3 vs M2-4"), kars(R["F13B3"], R["F13"], "F13-B3 vs F13"),
                       kars(R["M2_4kat"], R["M2"], "M2-4 vs M2")])
    K2.to_csv(os.path.join(O, "karsilastirmalar.csv"), index=False); print(K2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
