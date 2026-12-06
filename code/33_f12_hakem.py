"""
33_f12_hakem.py: F12 = F4/F1 uyuşmazlık hakemi (PROTOKOL 2026-11-27 ön kaydı).
Uzlaşı bileşenleri doğrudan kabul; yalnız bir modelin gördüğü bileşenlere RandomForest karar verir.
Hakem yalnız kat 0'ın 32 eğitim hastasında (iç kat 5/6 olasılıkları) eğitilir; doğrulama hastalarına bir kez uygulanır.
"""
import os, json, subprocess, sys
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

BASE = r"C:\Users\user\Desktop\amf_project\deneyler"
RAW = r"D:\amf_deneyler\nnUNet_raw\Dataset501_AMF"
F4D = r"D:\amf_deneyler\aday\F6_olasilik"; F1D = r"D:\amf_deneyler\aday\F12_F1olasilik"; F1K0 = r"D:\amf_deneyler\aday\F8_F1olasilik"
OUT = r"D:\amf_deneyler\aday\F12"; R = 48; S26 = np.ones((3, 3, 3), bool)
OZ = ["hacim", "f4_ort", "f4_maks", "f1_ort", "f1_maks", "goren_f1", "mf_uzak", "bz", "by", "bx", "uzama", "yog_ort", "yog_std", "taraf_n"]


def rd(f): return sitk.GetArrayFromImage(sitk.ReadImage(f))


def hasta(h, f4d, f1d):
    im = sitk.ReadImage(os.path.join(f4d, f"{h}.nii.gz"))
    p4 = np.load(os.path.join(f4d, f"{h}.npz"))["probabilities"].astype(np.float16)
    p1 = np.load(os.path.join(f1d, f"{h}.npz"))["probabilities"].astype(np.float16)
    a4, a1 = p4[1], p1[1]
    pk = (p4[1] + p4[2] + p1[0]) / 2; pa = (a4 + a1) / 2; del p4
    lab = np.zeros(pk.shape, np.uint8); lab[pk >= 0.5] = 2; lab[(pk >= 0.5) & (pa >= 0.5)] = 1; del pk, pa
    keep = np.zeros(lab.shape, bool); n = lab.shape[0]; mfc = {}
    for t, (lo, hi) in enumerate(((0, n // 2), (n // 2, n))):
        mf = np.zeros(lab.shape, bool); mf[lo:hi] = lab[lo:hi] == 2
        if not mf.any(): continue
        c = np.argwhere(mf).mean(0); mfc[t] = c
        keep[tuple(slice(max(int(round(ci)) - R, 0), min(int(round(ci)) + R, s)) for ci, s in zip(c, lab.shape))] = True
    M = (np.maximum(a4, a1) >= 0.5) & keep
    img = rd(os.path.join(RAW, "imagesTr", f"{h}_0000.nii.gz")).astype(np.float32); img = (img - img.mean()) / (img.std() + 1e-6)
    g = rd(os.path.join(RAW, "labelsTr", f"{h}.nii.gz")); lg, ng = ndi.label(g == 1, S26)
    lp, k = ndi.label(M, S26); rows = []
    for j, sl in enumerate(ndi.find_objects(lp), 1):
        cm = lp[sl] == j; v4 = a4[sl][cm].astype(np.float32); v1 = a1[sl][cm].astype(np.float32)
        cons = bool(((v4 >= 0.5) & (v1 >= 0.5)).any())
        c = np.argwhere(cm).mean(0) + np.array([s.start for s in sl]); t = int(c[0] >= n // 2)
        bb = [s.stop - s.start for s in sl]; hit = sorted(set(np.unique(lg[sl][cm])) - {0})
        rows.append(dict(hasta=h, bilesen=j, taraf=t, uzlasi=int(cons), hacim=int(cm.sum()), f4_ort=float(v4.mean()), f4_maks=float(v4.max()),
                         f1_ort=float(v1.mean()), f1_maks=float(v1.max()), goren_f1=int(v1.max() >= 0.5),
                         mf_uzak=float(np.linalg.norm(c - mfc[t])) if t in mfc else 999.0, bz=bb[0], by=bb[1], bx=bb[2],
                         uzama=max(bb) / max(min(bb), 1), yog_ort=float(img[sl][cm].mean()), yog_std=float(img[sl][cm].std()),
                         gt_idler=[int(i) for i in hit], gercek=int(bool(hit))))
    for r in rows: r["taraf_n"] = sum(q["taraf"] == r["taraf"] for q in rows)
    return rows, ng, (im, lab, lp)


def f1(rows, ngt, kabul):
    found = set(); fp = 0
    for r, a in zip(rows, kabul):
        if not a: continue
        if r["gt_idler"]: found |= {(r["hasta"], i) for i in r["gt_idler"]}
        else: fp += 1
    tp = len(found); return 2 * tp / max(2 * tp + fp + (ngt - tp), 1), tp, fp


def main():
    sp = json.load(open(r"D:\amf_deneyler\nnUNet_preprocessed\Dataset501_AMF\splits_final.json"))
    E, ngt = [], 0
    for k in (5, 6):
        for h in sp[k]["val"]:
            r, ng, _ = hasta(h, os.path.join(F4D, f"k{k}"), os.path.join(F1D, f"k{k}")); E += r; ngt += ng; print(h, len(r), "aday", flush=True)
    df = pd.DataFrame(E); df.to_csv(os.path.join(BASE, "sonuclar", "F12_bilesenler_egitim.csv"), index=False)
    U = df[df.uzlasi == 0].reset_index(drop=True)
    print(f"İç küme: {len(df)} aday, uzlaşı {int(df.uzlasi.sum())} ({int(df[df.uzlasi == 1].gercek.sum())} gerçek), "
          f"uyuşmazlık {len(U)} ({int(U.gercek.sum())} gerçek); GT bileşen {ngt}")
    s_uz = f1(E, ngt, [r["uzlasi"] == 1 for r in E]); s_hep = f1(E, ngt, [True] * len(E))
    print(f"İç küme yalnız uzlaşı: F1 {s_uz[0]:.3f} TP {s_uz[1]} YP {s_uz[2]}; tüm adaylar: F1 {s_hep[0]:.3f} TP {s_hep[1]} YP {s_hep[2]}")
    if U.gercek.sum() < 5:
        print("DURMA KURALI: gerçek uyuşmazlık bileşeni < 5; F12 eğitilemedi."); return
    X, y, g = U[OZ].values, U.gercek.values, U.hasta.values
    rf = lambda: RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1)
    oof = np.zeros(len(U))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = rf().fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    pmap = {(r.hasta, r.bilesen): p for r, p in zip(U.itertuples(), oof)}
    def kabul(e): return [r["uzlasi"] == 1 or pmap[(r["hasta"], r["bilesen"])] >= e for r in E]
    sk = [(f1(E, ngt, kabul(e))[0], e) for e in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    best = max(s for s, _ in sk); esik = max(e for s, e in sk if s == best); sb = f1(E, ngt, kabul(esik))
    print(f"OOF eşik {esik}: iç küme F1 {sb[0]:.3f} TP {sb[1]} YP {sb[2]}")
    son = rf().fit(X, y)
    print("Özellik önemleri:", dict(sorted(zip(OZ, np.round(son.feature_importances_, 3)), key=lambda x: -x[1])))
    os.makedirs(OUT, exist_ok=True); V = []
    for h in sp[0]["val"]:
        r, ng, (im, lab, lp) = hasta(h, os.path.join(F4D, "k0"), F1K0)
        out = np.where(lab == 2, 2, 0).astype(np.uint8)
        for q in r:
            q["olasilik"] = 1.0 if q["uzlasi"] else float(son.predict_proba(np.array([[q[o] for o in OZ]]))[0, 1])
            q["kabul"] = int(q["uzlasi"] == 1 or q["olasilik"] >= esik)
            if q["kabul"]: out[lp == q["bilesen"]] = 1
            V.append(q)
        o = sitk.GetImageFromArray(out); o.CopyInformation(im); sitk.WriteImage(o, os.path.join(OUT, f"{h}.nii.gz"), useCompression=True)
        print(h, "tamam", sum(q["kabul"] for q in r), "/", len(r), "bileşen kabul", flush=True)
    pd.DataFrame(V).to_csv(os.path.join(BASE, "sonuclar", "F12_bilesenler_dogrulama.csv"), index=False)
    subprocess.check_call([sys.executable, os.path.join(BASE, "kod", "05_degerlendir.py"), "F12_kat0", OUT],
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=os.path.join(BASE, "kod"))


if __name__ == "__main__":
    main()
