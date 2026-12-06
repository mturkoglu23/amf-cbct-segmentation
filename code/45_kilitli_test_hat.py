"""
45_kilitli_test_hat.py: KİLİTLİ TEST hattı ve analizi (PROTOKOL 2026-12-04 23:15 ön kaydı). Bir kez çalıştırılır.
1) F13 hakemi: 40 geliştirme hastasının kat-dışı uyuşmazlık bileşenleri (F13R_kat0, F13_kat1..4 doğrulama tabloları), donmuş ayarlar.
2) F13 (F4+F1 topluluk), F14 (F4+F5 topluluk), ablasyonlar F8/F13U/F14F; M1/M2/M8 ham ve MF kapılı.
3) Değerlendirme (GT = labelsTs kopyası), Wilcoxon + Holm, hasta düzeyinde bootstrap %95 GA.
"""
import os, sys, json, subprocess, importlib.util
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

KOD = os.path.dirname(os.path.abspath(__file__))
def yukle(ad, dosya):
    s = importlib.util.spec_from_file_location(ad, os.path.join(KOD, dosya)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
f13 = yukle("f13", "35_f13_kat.py"); an = yukle("an", "43_nihai_analiz.py")
from scipy.stats import wilcoxon as _w
class _P:  # tüm farklar sıfırsa Wilcoxon tanımsız: p=1 raporlanır
    def __init__(s, p): s.pvalue = p
an.wilcoxon = lambda a, b: _P(1.0) if np.allclose(np.asarray(a) - np.asarray(b), 0) else _w(a, b)
K = os.path.join("D:" + os.sep, "amf_deneyler", "kilitli_test"); T = os.path.join(K, "tahmin")
f13.RAW = os.path.join(K, "raw", "Dataset501_AMF")            # test görüntü/etiket kopyaları
S = os.path.join(f13.BASE, "sonuclar"); O = os.path.join(S, "kilitli_test"); os.makedirs(O, exist_ok=True)
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "nnUNet_raw": os.path.join(K, "raw")}
HASTALAR = sorted(f[:-7] for f in os.listdir(os.path.join(f13.RAW, "labelsTr")) if f.endswith(".nii.gz"))


def degerlendir(m, d):
    subprocess.check_call([sys.executable, os.path.join(KOD, "05_degerlendir.py"), f"KT_{m}", d], env=ENV, cwd=KOD)


def kapili(m):
    """M modelleri için MF kapısı (37_kapili_kat.py ile aynı kural, modelin kendi MF'si)."""
    import SimpleITK as sitk
    out = os.path.join(K, f"{m}K"); os.makedirs(out, exist_ok=True)
    for h in HASTALAR:
        im = sitk.ReadImage(os.path.join(T, m, f"{h}.nii.gz")); lab = sitk.GetArrayFromImage(im)
        keep, _ = f13.kapi(lab); b = lab.copy(); b[(b == 1) & ~keep] = 0; f13.yaz(b, im, out, h)
    return out


def main():
    # 1) Hakem
    tab = [os.path.join(S, "F13R_kat0_bilesenler_dogrulama.csv")] + [os.path.join(S, f"F13_kat{k}_bilesenler_dogrulama.csv") for k in range(1, 5)]
    D = pd.concat([pd.read_csv(f) for f in tab], ignore_index=True); U = D[D.uzlasi == 0]
    print(f"Hakem eğitimi: {len(D)} aday (40 hasta, kat-dışı), uyuşmazlık {len(U)} ({int(U.gercek.sum())} gerçek)")
    print("eğitim tablosundaki hasta sayısı:", D.hasta.nunique()); assert len(HASTALAR) == 10 and not set(D.hasta) & set(HASTALAR), "eğitim/test hasta kümesi hatası"
    rf = RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1).fit(U[f13.OZ].values, U.gercek.values)
    # 2) F13 ve F14 hatları
    for ad, ikinci in (("F13", "F1"), ("F14", "F5")):
        cik = {m: os.path.join(K, m) for m in ((f"{ad}F", f"{ad}U", ad) if ad == "F13" else ("F14F", "F14"))}; V = []
        for h in HASTALAR:
            r, ng, im, lab, keep, lp = f13.hasta(h, os.path.join(T, "F4"), os.path.join(T, ikinci))
            b = lab.copy(); b[(b == 1) & ~keep] = 0; f13.yaz(b, im, cik[f"{ad}F"], h)
            mf = np.where(lab == 2, 2, 0).astype(np.uint8); u = mf.copy(); f = mf.copy()
            for q in r:
                q["olasilik"] = 1.0 if q["uzlasi"] else float(rf.predict_proba(np.array([[q[o] for o in f13.OZ]]))[0, 1])
                q["kabul"] = int(q["uzlasi"] == 1 or (ad == "F13" and q["olasilik"] >= f13.ESIK))
                if q["uzlasi"]: u[lp == q["bilesen"]] = 1
                if q["kabul"]: f[lp == q["bilesen"]] = 1
                V.append(q)
            if ad == "F13": f13.yaz(u, im, cik["F13U"], h); f13.yaz(f, im, cik["F13"], h)
            else: f13.yaz(u, im, cik["F14"], h)
            print(ad, h, "kabul", sum(q["kabul"] for q in r), "/", len(r), flush=True)
        pd.DataFrame(V).to_csv(os.path.join(O, f"{ad}_bilesenler.csv"), index=False)
        for m, d in cik.items(): degerlendir(m, d)
    # F8 adı: F13F = F4+F1 füzyonu + kapı
    for m in ("M1", "M2", "M8"):
        degerlendir(m, os.path.join(T, m)); degerlendir(f"{m}K", kapili(m))
    # 3) Analiz
    MOD = ["M1", "M2", "M8", "M1K", "M2K", "M8K", "F13F", "F13U", "F13", "F14F", "F14"]
    R = {m: pd.read_csv(os.path.join(S, f"KT_{m}_hasta.csv")).set_index("hasta").sort_index() for m in MOD}
    Tz = pd.DataFrame({m: an.ozet(R[m]) for m in MOD}).T; Tz.to_csv(os.path.join(O, "ozet.csv"))
    print("\n=== KİLİTLİ TEST özet (10 hasta) ===\n", Tz[["n", "amf_dice", "amf_nsd", "mf_dice", "bulunan", "gt", "yp", "bilesen_f1"]].round(3).to_string())
    an.O = O
    for ana, refs, nm in (("F13", ["M1", "M2", "M8"], "DOGRULAYICI_F13_vs_ref"), ("F14", ["M1", "M2", "M8"], "ikincil_F14_vs_ref"),
                          ("F14", ["F13"], "ikincil_F14_vs_F13"), ("F13", ["F13U", "F13F"], "ikincil_F13_ablasyon")):
        df = an.karsilastir(R, ana, refs, nm); print(f"\n=== {nm} ===\n", df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
