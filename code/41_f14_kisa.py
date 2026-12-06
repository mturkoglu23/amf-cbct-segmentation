"""
41_f14_kisa.py: Kısa F14 (PROTOKOL 2026-12-03 değişikliği). F4 + F5 füzyonu + MF kapısı + uzlaşı; hakem (RandomForest) YOK,
dolayısıyla iç kat eğitimi gerekmez. Sabitler 35_f13_kat.py'den alınır.
Kullanım: python 41_f14_kisa.py <dis_kat> [--kontrol]
  --kontrol: F5 yerine F1 kullanılır; çıktılar F8_kat* ve F13U (kat 0'da F13UR_kat0) ile birebir aynı olmalı.
Çıktılar: F14F (füzyon+kapı, ablasyon) ve F14 (uzlaşı).
"""
import os, sys, subprocess, importlib.util, json
import numpy as np, pandas as pd

_s = importlib.util.spec_from_file_location("f13", os.path.join(os.path.dirname(os.path.abspath(__file__)), "35_f13_kat.py"))
f13 = importlib.util.module_from_spec(_s); _s.loader.exec_module(f13)
BASE, SPLITS, ADAY, BK = f13.BASE, f13.SPLITS, f13.ADAY, f13.BK


def main():
    k = int(sys.argv[1]); kontrol = "--kontrol" in sys.argv; ad = "F14KK" if kontrol else "F14"
    f4 = os.path.join(ADAY, "F6_olasilik", "k0") if k == 0 else os.path.join(BK, "olasilik", "F4", f"k{k}")
    if kontrol:
        f2 = f13.klasorler(k)[0]["dis"][1]
    else:
        f2 = os.path.join(BK, "olasilik", "F5", f"k{k}")
    sp = json.load(open(SPLITS)); cik = {f"{ad}F": os.path.join(BK, f"{ad}F", f"k{k}"), ad: os.path.join(BK, ad, f"k{k}")}; V = []
    for h in sp[k]["val"]:
        r, ng, im, lab, keep, lp = f13.hasta(h, f4, f2)
        b = lab.copy(); b[(b == 1) & ~keep] = 0; f13.yaz(b, im, cik[f"{ad}F"], h)
        u = np.where(lab == 2, 2, 0).astype(np.uint8)
        for q in r:
            if q["uzlasi"]: u[lp == q["bilesen"]] = 1
            V.append(q)
        f13.yaz(u, im, cik[ad], h)
        print(h, "tamam", sum(q["uzlasi"] for q in r), "/", len(r), "uzlaşı", flush=True)
    pd.DataFrame(V).to_csv(os.path.join(BASE, "sonuclar", f"{ad}_kat{k}_bilesenler.csv"), index=False)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for m, d in cik.items():
        subprocess.check_call([sys.executable, os.path.join(BASE, "kod", "05_degerlendir.py"), f"{m}_kat{k}", d], env=env, cwd=os.path.join(BASE, "kod"))


if __name__ == "__main__":
    main()
