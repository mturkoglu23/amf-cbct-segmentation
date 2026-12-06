"""
35_f13_kat.py: Donmuş F13 tarifini bir dış kata uygular (PROTOKOL 2026-11-27, 5 kat ön kaydı).
Kullanım: python 35_f13_kat.py <dis_kat>
  - Hakem: dış katın 32 eğitim hastası, iç yarı modellerinin olasılıkları (aday eşiği 0,3, hakem eşiği 0,5 SABİT).
  - Ablasyonlar: F4K (F4 + kendi MF kapısı), F8 (füzyon + kapı), F13U (yalnız uzlaşı), F13.
  - Kat 0'da isimlere 'R' eki eklenir (yeniden üretim kontrolü: F13R_kat0 = F13_kat0 olmalı).
"""
import os, sys, json, subprocess
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier

BASE = r"C:\Users\user\Desktop\amf_project\deneyler"
RAW = os.path.join("D:" + os.sep, "amf_deneyler", "nnUNet_raw", "Dataset501_AMF")
SPLITS = os.path.join("D:" + os.sep, "amf_deneyler", "nnUNet_preprocessed", "Dataset501_AMF", "splits_final.json")
ADAY = os.path.join("D:" + os.sep, "amf_deneyler", "aday")
BK = os.path.join("D:" + os.sep, "amf_deneyler", "bes_kat")
R = 48; S26 = np.ones((3, 3, 3), bool); TA = 0.3; ESIK = 0.5
OZ = ["hacim", "f4_ort", "f4_maks", "f1_ort", "f1_maks", "goren_f1", "mf_uzak", "bz", "by", "bx", "uzama", "yog_ort", "yog_std", "taraf_n"]


def klasorler(k):
    """(F4 klasörü, F1 klasörü) — idx: iç bölme indeksi veya dış kat."""
    if k == 0:
        return {5: (os.path.join(ADAY, "F6_olasilik", "k5"), os.path.join(ADAY, "F12_F1olasilik", "k5")),
                6: (os.path.join(ADAY, "F6_olasilik", "k6"), os.path.join(ADAY, "F12_F1olasilik", "k6")),
                "dis": (os.path.join(ADAY, "F6_olasilik", "k0"), os.path.join(ADAY, "F8_F1olasilik"))}, (5, 6)
    i = 7 + 2 * (k - 1); d = {}
    for idx in (i, i + 1):
        d[idx] = (os.path.join(BK, "olasilik", "F4", f"k{idx}"), os.path.join(BK, "olasilik", "F1", f"k{idx}"))
    d["dis"] = (os.path.join(BK, "olasilik", "F4", f"k{k}"), os.path.join(BK, "olasilik", "F1", f"k{k}"))
    return d, (i, i + 1)


def rd(f): return sitk.GetArrayFromImage(sitk.ReadImage(f))


def kapi(lab):
    keep = np.zeros(lab.shape, bool); n = lab.shape[0]; mfc = {}
    for t, (lo, hi) in enumerate(((0, n // 2), (n // 2, n))):
        mf = np.zeros(lab.shape, bool); mf[lo:hi] = lab[lo:hi] == 2
        if not mf.any(): continue
        c = np.argwhere(mf).mean(0); mfc[t] = c
        keep[tuple(slice(max(int(round(ci)) - R, 0), min(int(round(ci)) + R, s)) for ci, s in zip(c, lab.shape))] = True
    return keep, mfc


def hasta(h, f4d, f1d):
    im = sitk.ReadImage(os.path.join(f4d, f"{h}.nii.gz"))
    p4 = np.load(os.path.join(f4d, f"{h}.npz"))["probabilities"].astype(np.float16)
    p1 = np.load(os.path.join(f1d, f"{h}.npz"))["probabilities"].astype(np.float16)
    a4, a1 = p4[1], p1[1]
    pk = (p4[1] + p4[2] + p1[0]) / 2; pa = (a4 + a1) / 2; del p4
    lab = np.zeros(pk.shape, np.uint8); lab[pk >= 0.5] = 2; lab[(pk >= 0.5) & (pa >= 0.5)] = 1; del pk, pa
    keep, mfc = kapi(lab); n = lab.shape[0]
    img = rd(os.path.join(RAW, "imagesTr", f"{h}_0000.nii.gz")).astype(np.float32); img = (img - img.mean()) / (img.std() + 1e-6)
    g = rd(os.path.join(RAW, "labelsTr", f"{h}.nii.gz")); lg, ng = ndi.label(g == 1, S26)
    lp, _ = ndi.label((np.maximum(a4, a1) >= TA) & keep, S26); rows = []
    for j, sl in enumerate(ndi.find_objects(lp), 1):
        cm = lp[sl] == j; v4 = a4[sl][cm].astype(np.float32); v1 = a1[sl][cm].astype(np.float32)
        c = np.argwhere(cm).mean(0) + np.array([s.start for s in sl]); t = int(c[0] >= n // 2)
        bb = [s.stop - s.start for s in sl]; hit = sorted(set(np.unique(lg[sl][cm])) - {0})
        rows.append(dict(hasta=h, bilesen=j, taraf=t, uzlasi=int(((v4 >= 0.5) & (v1 >= 0.5)).any()), hacim=int(cm.sum()),
                         f4_ort=float(v4.mean()), f4_maks=float(v4.max()), f1_ort=float(v1.mean()), f1_maks=float(v1.max()),
                         goren_f1=int(v1.max() >= 0.5), mf_uzak=float(np.linalg.norm(c - mfc[t])) if t in mfc else 999.0,
                         bz=bb[0], by=bb[1], bx=bb[2], uzama=max(bb) / max(min(bb), 1),
                         yog_ort=float(img[sl][cm].mean()), yog_std=float(img[sl][cm].std()),
                         gt_idler=[int(i) for i in hit], gercek=int(bool(hit))))
    for r in rows: r["taraf_n"] = sum(q["taraf"] == r["taraf"] for q in rows)
    return rows, ng, im, lab, keep, lp


def yaz(a, im, d, h):
    os.makedirs(d, exist_ok=True); o = sitk.GetImageFromArray(a.astype(np.uint8)); o.CopyInformation(im)
    sitk.WriteImage(o, os.path.join(d, f"{h}.nii.gz"), useCompression=True)


def main():
    k = int(sys.argv[1]); ek = "R" if k == 0 else ""
    sp = json.load(open(SPLITS)); kl, ic = klasorler(k)
    E, ngt = [], 0
    for idx in ic:
        for h in sp[idx]["val"]:
            r, ng, *_ = hasta(h, *kl[idx]); E += r; ngt += ng; print(h, len(r), "aday", flush=True)
    df = pd.DataFrame(E); df.to_csv(os.path.join(BASE, "sonuclar", f"F13{ek}_kat{k}_bilesenler_egitim.csv"), index=False)
    U = df[df.uzlasi == 0].reset_index(drop=True)
    print(f"Kat {k} iç küme: {len(df)} aday, uzlaşı {int(df.uzlasi.sum())}, uyuşmazlık {len(U)} ({int(U.gercek.sum())} gerçek); GT {ngt}")
    rf = None
    if U.gercek.sum() >= 5 and (U.gercek == 0).sum() >= 1:
        rf = RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1).fit(U[OZ].values, U.gercek.values)
    else:
        print("DURMA KURALI: gerçek uyuşmazlık < 5; F13 bu katta yalnız uzlaşı ile raporlanır (F13 = F13U).")
    cik = {m: os.path.join(BK, f"{m}{ek}", f"k{k}") for m in ("F4K", "F8", "F13U", "F13")}; V = []
    for h in sp[k]["val"]:
        r, ng, im, lab, keep, lp = hasta(h, *kl["dis"])
        a4 = rd(os.path.join(kl["dis"][0], f"{h}.nii.gz")); k4, _ = kapi(a4); b = a4.copy(); b[(b == 1) & ~k4] = 0; yaz(b, im, cik["F4K"], h)
        b = lab.copy(); b[(b == 1) & ~keep] = 0; yaz(b, im, cik["F8"], h)
        mf = np.where(lab == 2, 2, 0).astype(np.uint8); u = mf.copy(); f = mf.copy()
        for q in r:
            q["olasilik"] = 1.0 if q["uzlasi"] else (float(rf.predict_proba(np.array([[q[o] for o in OZ]]))[0, 1]) if rf is not None else 0.0)
            q["kabul"] = int(q["uzlasi"] == 1 or q["olasilik"] >= ESIK)
            if q["uzlasi"]: u[lp == q["bilesen"]] = 1
            if q["kabul"]: f[lp == q["bilesen"]] = 1
            V.append(q)
        yaz(u, im, cik["F13U"], h); yaz(f, im, cik["F13"], h)
        print(h, "tamam", sum(q["kabul"] for q in r), "/", len(r), "kabul", flush=True)
    pd.DataFrame(V).to_csv(os.path.join(BASE, "sonuclar", f"F13{ek}_kat{k}_bilesenler_dogrulama.csv"), index=False)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for m, d in cik.items():
        subprocess.check_call([sys.executable, os.path.join(BASE, "kod", "05_degerlendir.py"), f"{m}{ek}_kat{k}", d], env=env, cwd=os.path.join(BASE, "kod"))


if __name__ == "__main__":
    main()
