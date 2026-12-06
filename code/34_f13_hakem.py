"""
34_f13_hakem.py: F13 = F12 + iç kümede seçilen aday eşiği (PROTOKOL 2026-11-27 ön kaydı).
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
OUT = r"D:\amf_deneyler\aday\F13"; TA = [0.5, 0.3, 0.2, 0.1, 0.05]; R = 48; S26 = np.ones((3, 3, 3), bool)
SPLITS = os.path.join("D:" + os.sep, "amf_deneyler", "nnUNet_preprocessed", "Dataset501_AMF", "splits_final.json")
OZ = ["hacim", "f4_ort", "f4_maks", "f1_ort", "f1_maks", "goren_f1", "mf_uzak", "bz", "by", "bx", "uzama", "yog_ort", "yog_std", "taraf_n"]


def rd(f): return sitk.GetArrayFromImage(sitk.ReadImage(f))


def hasta(h, f4d, f1d, tlist=TA):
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
    img = rd(os.path.join(RAW, "imagesTr", f"{h}_0000.nii.gz")).astype(np.float32); img = (img - img.mean()) / (img.std() + 1e-6)
    g = rd(os.path.join(RAW, "labelsTr", f"{h}.nii.gz")); lg, ng = ndi.label(g == 1, S26)
    mx = np.maximum(a4, a1); sonuc = {}
    for ta in tlist:
        lp, k = ndi.label((mx >= ta) & keep, S26); rows = []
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
        sonuc[ta] = (rows, lp)
    gtv = {int(i): int(v) for i, v in zip(*np.unique(lg[lg > 0], return_counts=True))}
    return sonuc, ng, (im, lab, gtv)


def f1(rows, ngt, kabul):
    found = set(); fp = 0
    for r, a in zip(rows, kabul):
        if not a: continue
        if r["gt_idler"]: found |= {(r["hasta"], i) for i in r["gt_idler"]}
        else: fp += 1
    tp = len(found); return 2 * tp / max(2 * tp + fp + (ngt - tp), 1), tp, fp


def secim(E, ngt):
    df = pd.DataFrame(E); U = df[df.uzlasi == 0].reset_index(drop=True)
    if U.gercek.sum() < 5: return None
    X, y, g = U[OZ].values, U.gercek.values, U.hasta.values
    oof = np.zeros(len(U))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = RF().fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    pmap = {(r.hasta, r.bilesen): p for r, p in zip(U.itertuples(), oof)}
    kab = lambda e: [r["uzlasi"] == 1 or pmap[(r["hasta"], r["bilesen"])] >= e for r in E]
    sk = [(f1(E, ngt, kab(e))[0], e) for e in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    best = max(x for x, _ in sk); esik = max(e for x, e in sk if x == best)
    return f1(E, ngt, kab(esik)), esik, U


def RF(): return RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1)


def main():
    sp = json.load(open(SPLITS))
    E = {t: [] for t in TA}; ngt = 0; ulas, ulasma = [], []
    for k in (5, 6):
        for h in sp[k]["val"]:
            sn, ng, (_, _, gtv) = hasta(h, os.path.join(F4D, f"k{k}"), os.path.join(F1D, f"k{k}")); ngt += ng
            for t in TA: E[t] += sn[t][0]
            hit = set(i for r in sn[min(TA)][0] for i in r["gt_idler"])
            for i, v in gtv.items(): (ulas if i in hit else ulasma).append(v)
            print(h, flush=True)
    q = lambda a: np.percentile(a, [0, 25, 50, 75, 100]).round(0).tolist() if a else []
    print(f"İç küme GT boyutu (voksel; min,Q1,medyan,Q3,maks) — t={min(TA)} ile ulaşılan n={len(ulas)}: {q(ulas)}; ulaşılamayan n={len(ulasma)}: {q(ulasma)}")
    sonuc = {}
    for t in TA:
        r = secim(E[t], ngt)
        if r is None: print(f"t_aday {t}: gerçek uyuşmazlık < 5, atlandı"); continue
        (fs, tp, fp), esik, U = r; sonuc[t] = (fs, esik, U)
        print(f"t_aday {t}: aday {len(E[t])}, uyuşmazlık {len(U)} ({int(U.gercek.sum())} gerçek); OOF hakem eşiği {esik}: iç F1 {fs:.3f} TP {tp} YP {fp}")
    if not sonuc: print("DURMA KURALI: F13 eğitilemedi."); return
    best = max(v[0] for v in sonuc.values()); ta = max(t for t, v in sonuc.items() if v[0] == best); _, esik, U = sonuc[ta]
    print(f"SEÇİLEN: t_aday {ta}, hakem eşiği {esik}")
    pd.DataFrame(E[ta]).to_csv(os.path.join(BASE, "sonuclar", "F13_bilesenler_egitim.csv"), index=False)
    son = RF().fit(U[OZ].values, U.gercek.values)
    os.makedirs(OUT, exist_ok=True); V = []
    for h in sp[0]["val"]:
        sn, ng, (im, lab, _) = hasta(h, os.path.join(F4D, "k0"), F1K0, [ta]); r, lp = sn[ta]
        out = np.where(lab == 2, 2, 0).astype(np.uint8)
        for q_ in r:
            q_["olasilik"] = 1.0 if q_["uzlasi"] else float(son.predict_proba(np.array([[q_[o] for o in OZ]]))[0, 1])
            q_["kabul"] = int(q_["uzlasi"] == 1 or q_["olasilik"] >= esik)
            if q_["kabul"]: out[lp == q_["bilesen"]] = 1
            V.append(q_)
        o = sitk.GetImageFromArray(out); o.CopyInformation(im); sitk.WriteImage(o, os.path.join(OUT, f"{h}.nii.gz"), useCompression=True)
        print(h, "tamam", sum(x["kabul"] for x in r), "/", len(r), "bileşen kabul", flush=True)
    pd.DataFrame(V).to_csv(os.path.join(BASE, "sonuclar", "F13_bilesenler_dogrulama.csv"), index=False)
    subprocess.check_call([sys.executable, os.path.join(BASE, "kod", "05_degerlendir.py"), "F13_kat0", OUT],
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=os.path.join(BASE, "kod"))


if __name__ == "__main__":
    main()
