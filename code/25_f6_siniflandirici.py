"""
25_f6_siniflandirici.py: F6 = F4 + MF kapısı + bileşen sınıflandırıcısı (PROTOKOL 2026-11-25 ön kaydı).
- Eğitim adayları: iç kat 5 ve 6 tahminleri (kat 0'ın 32 eğitim hastası; her hasta kendisini görmemiş modelden).
- Doğrulama: kat 0 modelinin 8 doğrulama hastası tahmini; sınıflandırıcı ve eşik bunlardan HİÇ etkilenmez.
Çıktılar: D:\amf_deneyler\aday\F6 (filtreli tahminler), D:\amf_deneyler\aday\F6_kapisiz_kontrol (yalnızca kapı; F4K ile aynı olmalı),
          sonuclar/F6_bilesenler_egitim.csv, sonuclar/F6_bilesenler_dogrulama.csv, loglar/F6_siniflandirici.log
"""
import os, glob, json, subprocess, sys
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; PY = sys.executable
OLAS = r"D:\amf_deneyler\aday\F6_olasilik"; RAW = r"D:\amf_deneyler\nnUNet_raw\Dataset501_AMF"
R = 48; S26 = np.ones((3, 3, 3), bool)
OZ = ["hacim", "p_ort", "p_max", "mf_uzak", "dz", "dy", "dx", "bz", "by", "bx", "uzama", "yog_ort", "yog_std", "taraf_n", "taraf_sira"]


def rd(f): return sitk.GetArrayFromImage(sitk.ReadImage(f))


def kapi(a):
    keep = np.zeros(a.shape, bool); n = a.shape[0]; mfc = {}
    for t, (lo, hi) in enumerate(((0, n // 2), (n // 2, n))):
        mf = np.zeros(a.shape, bool); mf[lo:hi] = a[lo:hi] == 2
        if not mf.any(): continue
        c = np.argwhere(mf).mean(0); mfc[t] = c
        keep[tuple(slice(max(int(round(ci)) - R, 0), min(int(round(ci)) + R, s)) for ci, s in zip(c, a.shape))] = True
    b = a.copy(); b[(b == 1) & ~keep] = 0
    return b, mfc


def adaylar(h, klasor):
    seg_f = os.path.join(klasor, f"{h}.nii.gz"); im = sitk.ReadImage(seg_f); a = sitk.GetArrayFromImage(im)
    p = np.load(os.path.join(klasor, f"{h}.npz"))["probabilities"].astype(np.float32)
    if p.shape[1:] != a.shape: raise RuntimeError(f"{h}: olasılık şekli {p.shape} / seg {a.shape}")
    img = rd(os.path.join(RAW, "imagesTr", f"{h}_0000.nii.gz")).astype(np.float32)
    g = rd(os.path.join(RAW, "labelsTr", f"{h}.nii.gz")); lg, ng = ndi.label(g == 1, S26)
    b, mfc = kapi(a); lp, npred = ndi.label(b == 1, S26); n = a.shape[0]
    rows = []
    for j in range(1, npred + 1):
        m = lp == j; idx = np.argwhere(m); c = idx.mean(0); t = 0 if c[0] < n // 2 else 1
        mc = mfc.get(t, c); ext = idx.max(0) - idx.min(0) + 1; pa = p[1][m]
        hit = sorted(set(np.unique(lg[m])) - {0})
        rows.append(dict(hasta=h, bilesen=j, taraf=t, hacim=int(m.sum()), p_ort=float(pa.mean()), p_max=float(pa.max()),
                         mf_uzak=float(np.linalg.norm(c - mc)), dz=float(c[0] - mc[0]), dy=float(c[1] - mc[1]), dx=float(c[2] - mc[2]),
                         bz=int(ext[0]), by=int(ext[1]), bx=int(ext[2]), uzama=float(ext.max() / ext.min()),
                         yog_ort=float(img[m].mean()), yog_std=float(img[m].std()), gt_idler=json.dumps([int(x) for x in hit]), gercek=int(bool(hit))))
    df = pd.DataFrame(rows)
    if len(df):
        df["taraf_n"] = df.groupby("taraf").bilesen.transform("count")
        df["taraf_sira"] = df.groupby("taraf").p_max.rank(ascending=False, method="first")
    return df, ng, (im, b, lp)


def f1(df, ngt, keep):
    found = set(); fp = 0
    for (_, r), k in zip(df.iterrows(), keep):
        if not k: continue
        ids = json.loads(r.gt_idler)
        if ids: found |= {(r.hasta, i) for i in ids}
        else: fp += 1
    tp = len(found); fn = ngt - tp
    return 2 * tp / (2 * tp + fp + fn), tp, fp


def main():
    sp = json.load(open(r"D:\amf_deneyler\nnUNet_preprocessed\Dataset501_AMF\splits_final.json"))
    egit, ngt_e = [], 0
    for k in (5, 6):
        for h in sp[k]["val"]:
            d, ng, _ = adaylar(h, os.path.join(OLAS, f"k{k}")); egit.append(d); ngt_e += ng
    E = pd.concat(egit, ignore_index=True); E.to_csv(os.path.join(BASE, "sonuclar", "F6_bilesenler_egitim.csv"), index=False)
    print(f"Eğitim adayları: {len(E)} bileşen ({E.gercek.sum()} gerçek, {(1 - E.gercek).sum()} YP), GT bileşen {ngt_e}")
    rf = lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1)
    oof = np.zeros(len(E))
    for tr, te in GroupKFold(5).split(E, groups=E.hasta):
        oof[te] = rf().fit(E.iloc[tr][OZ], E.iloc[tr].gercek).predict_proba(E.iloc[te][OZ])[:, 1]
    esikler = np.round(np.arange(0.05, 0.96, 0.05), 2); sk = []
    for e in esikler:
        s, tp, fp = f1(E, ngt_e, oof >= e); sk.append((s, -e, e, tp, fp))
    base_s, base_tp, base_fp = f1(E, ngt_e, np.ones(len(E), bool))
    best = max(sk); esik = best[2]
    print(f"Eğitim (filtresiz kapı): F1 {base_s:.3f} TP {base_tp}/{ngt_e} YP {base_fp}")
    print(f"Eğitim OOF en iyi eşik {esik}: F1 {best[0]:.3f} TP {best[3]}/{ngt_e} YP {best[4]}")
    model = rf().fit(E[OZ], E.gercek)
    # Doğrulama (kat 0): yalnızca uygulama
    out = r"D:\amf_deneyler\aday\F6"; kon = r"D:\amf_deneyler\aday\F6_kapisiz_kontrol"
    os.makedirs(out, exist_ok=True); os.makedirs(kon, exist_ok=True); V = []
    for h in sp[0]["val"]:
        d, ng, (im, b, lp) = adaylar(h, os.path.join(OLAS, "k0"))
        o = sitk.GetImageFromArray(b.astype(np.uint8)); o.CopyInformation(im); sitk.WriteImage(o, os.path.join(kon, f"{h}.nii.gz"), useCompression=True)
        c = b.copy()
        if len(d):
            d["olasilik"] = model.predict_proba(d[OZ])[:, 1]; d["tutuldu"] = (d.olasilik >= esik).astype(int)
            for _, r in d[d.tutuldu == 0].iterrows(): c[lp == r.bilesen] = 0
            V.append(d)
        o = sitk.GetImageFromArray(c.astype(np.uint8)); o.CopyInformation(im); sitk.WriteImage(o, os.path.join(out, f"{h}.nii.gz"), useCompression=True)
    pd.concat(V, ignore_index=True).to_csv(os.path.join(BASE, "sonuclar", "F6_bilesenler_dogrulama.csv"), index=False)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for kod, dd in (("F6kontrol_kat0", kon), ("F6_kat0", out)):
        subprocess.check_call([PY, os.path.join(BASE, "kod", "05_degerlendir.py"), kod, dd], env=env, cwd=os.path.join(BASE, "kod"))


if __name__ == "__main__":
    main()
