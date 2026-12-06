"""
38_f14_kat.py: F14 = donmuş F13 tarifi, F1 bileşeni yerine F5 (505 + MIL 0,05). PROTOKOL 2026-12-01 F14 ön kaydı.
Kullanım: python 38_f14_kat.py <dis_kat> [--kontrol]
  --kontrol: F5 yerine F1 olasılıkları kullanılır, çıktı adı F14KONTROL (kat 0'da F13_kat0 ile birebir aynı olmalı).
Tüm sabitler ve işlevler 35_f13_kat.py'den alınır; burada yalnız klasörler ve çıktı adları değişir.
"""
import os, sys, json, subprocess, importlib.util
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

_s = importlib.util.spec_from_file_location("f13", os.path.join(os.path.dirname(os.path.abspath(__file__)), "35_f13_kat.py"))
f13 = importlib.util.module_from_spec(_s); _s.loader.exec_module(f13)
BASE, SPLITS, ADAY, BK, OZ, ESIK = f13.BASE, f13.SPLITS, f13.ADAY, f13.BK, f13.OZ, f13.ESIK


def klasorler(k, kontrol):
    """(F4 klasörü, ikinci model klasörü) — idx: iç bölme indeksi veya 'dis'."""
    if kontrol:
        return f13.klasorler(k)
    f4 = {5: os.path.join(ADAY, "F6_olasilik", "k5"), 6: os.path.join(ADAY, "F6_olasilik", "k6"), 0: os.path.join(ADAY, "F6_olasilik", "k0")}
    ic = (5, 6) if k == 0 else (7 + 2 * (k - 1), 8 + 2 * (k - 1))
    yol = lambda m, x: f4[x] if (m == "F4" and k == 0) else os.path.join(BK, "olasilik", m, f"k{x}")
    d = {x: (yol("F4", x), yol("F5", x)) for x in ic}
    d["dis"] = (yol("F4", k), yol("F5", k))
    return d, ic


def main():
    k = int(sys.argv[1]); kontrol = "--kontrol" in sys.argv; ad = "F14KONTROL" if kontrol else "F14"
    sp = json.load(open(SPLITS)); kl, ic = klasorler(k, kontrol)
    E, ngt = [], 0
    for idx in ic:
        for h in sp[idx]["val"]:
            r, ng, *_ = f13.hasta(h, *kl[idx]); E += r; ngt += ng; print(h, len(r), "aday", flush=True)
    df = pd.DataFrame(E); df.to_csv(os.path.join(BASE, "sonuclar", f"{ad}_kat{k}_bilesenler_egitim.csv"), index=False)
    U = df[df.uzlasi == 0].reset_index(drop=True)
    print(f"Kat {k} iç küme: {len(df)} aday, uzlaşı {int(df.uzlasi.sum())}, uyuşmazlık {len(U)} ({int(U.gercek.sum())} gerçek); GT {ngt}")
    rf = None
    if U.gercek.sum() >= 5 and (U.gercek == 0).sum() >= 1:
        rf = RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1).fit(U[OZ].values, U.gercek.values)
    else:
        print(f"DURMA KURALI: gerçek uyuşmazlık < 5; {ad} bu katta yalnız uzlaşı ile raporlanır.")
    cik = {m: os.path.join(BK, m, f"k{k}") for m in (f"{ad}F", f"{ad}U", ad)}; V = []
    for h in sp[k]["val"]:
        r, ng, im, lab, keep, lp = f13.hasta(h, *kl["dis"])
        b = lab.copy(); b[(b == 1) & ~keep] = 0; f13.yaz(b, im, cik[f"{ad}F"], h)
        mf = np.where(lab == 2, 2, 0).astype(np.uint8); u = mf.copy(); f = mf.copy()
        for q in r:
            q["olasilik"] = 1.0 if q["uzlasi"] else (float(rf.predict_proba(np.array([[q[o] for o in OZ]]))[0, 1]) if rf is not None else 0.0)
            q["kabul"] = int(q["uzlasi"] == 1 or q["olasilik"] >= ESIK)
            if q["uzlasi"]: u[lp == q["bilesen"]] = 1
            if q["kabul"]: f[lp == q["bilesen"]] = 1
            V.append(q)
        f13.yaz(u, im, cik[f"{ad}U"], h); f13.yaz(f, im, cik[ad], h)
        print(h, "tamam", sum(q["kabul"] for q in r), "/", len(r), "kabul", flush=True)
    pd.DataFrame(V).to_csv(os.path.join(BASE, "sonuclar", f"{ad}_kat{k}_bilesenler_dogrulama.csv"), index=False)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for m, d in cik.items():
        subprocess.check_call([sys.executable, os.path.join(BASE, "kod", "05_degerlendir.py"), f"{m}_kat{k}", d], env=env, cwd=os.path.join(BASE, "kod"))


if __name__ == "__main__":
    main()
