"""
26_f7_yama.py: F7 = F4 + MF kapısı + 3B CNN yama sınıflandırıcısı (PROTOKOL 2026-11-26 ön kaydı).
Eğitim: kat 0'ın 32 eğitim hastası (iç kat 5/6 olasılıkları). Doğrulama hastaları yalnızca son uygulamada kullanılır.
"""
import os, json, subprocess, sys, random
import numpy as np, pandas as pd, SimpleITK as sitk, torch, torch.nn as nn
from scipy import ndimage as ndi
from sklearn.model_selection import GroupKFold

BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; OLAS = r"D:\amf_deneyler\aday\F6_olasilik"
RAW = r"D:\amf_deneyler\nnUNet_raw\Dataset501_AMF"; R = 48; S26 = np.ones((3, 3, 3), bool); H = 16
torch.manual_seed(0); np.random.seed(0); random.seed(0); dev = "cuda"


def rd(f): return sitk.GetArrayFromImage(sitk.ReadImage(f))


def kapi_maske(a):
    keep = np.zeros(a.shape, bool); n = a.shape[0]
    for lo, hi in ((0, n // 2), (n // 2, n)):
        mf = np.zeros(a.shape, bool); mf[lo:hi] = a[lo:hi] == 2
        if not mf.any(): continue
        c = np.argwhere(mf).mean(0)
        keep[tuple(slice(max(int(round(ci)) - R, 0), min(int(round(ci)) + R, s)) for ci, s in zip(c, a.shape))] = True
    return keep


def hasta_yukle(h, klasor):
    im = sitk.ReadImage(os.path.join(klasor, f"{h}.nii.gz")); a = sitk.GetArrayFromImage(im)
    p = np.load(os.path.join(klasor, f"{h}.npz"))["probabilities"][1].astype(np.float32)
    img = rd(os.path.join(RAW, "imagesTr", f"{h}_0000.nii.gz")).astype(np.float32); img = (img - img.mean()) / (img.std() + 1e-6)
    g = rd(os.path.join(RAW, "labelsTr", f"{h}.nii.gz")); lg, ng = ndi.label(g == 1, S26)
    return im, a, p, img, lg, ng, kapi_maske(a)


def yama(vol, c):
    pv = np.pad(vol, H, mode="constant"); c = [int(round(x)) + H for x in c]
    return pv[c[0] - H:c[0] + H, c[1] - H:c[1] + H, c[2] - H:c[2] + H]


def adaylar(h, klasor, egitim):
    im, a, p, img, lg, ng, keep = hasta_yukle(h, klasor); out = []
    turler = [("argmax", (a == 1) & keep)] + ([("p02", (p >= 0.2) & keep)] if egitim else [])
    for tur, m in turler:
        lp, n = ndi.label(m, S26)
        for j in range(1, n + 1):
            cm = lp == j; c = np.argwhere(cm).mean(0); hit = sorted(set(np.unique(lg[cm])) - {0})
            x = np.stack([yama(img, c), yama(p, c), yama(cm.astype(np.float32), c)])
            out.append(dict(hasta=h, tur=tur, bilesen=j, gt_idler=[int(i) for i in hit], gercek=int(bool(hit)), x=x))
    return out, ng, (im, a, keep)


class Ag(nn.Module):
    def __init__(s):
        super().__init__(); L = []; ci = 3
        for co in (16, 32, 64, 128):
            L += [nn.Conv3d(ci, co, 3, padding=1), nn.BatchNorm3d(co), nn.ReLU(inplace=True), nn.Conv3d(co, co, 3, padding=1), nn.BatchNorm3d(co), nn.ReLU(inplace=True), nn.MaxPool3d(2)]; ci = co
        s.f = nn.Sequential(*L); s.o = nn.Linear(128, 1)
    def forward(s, x): return s.o(s.f(x).mean((2, 3, 4))).squeeze(1)


def egit(X, y):
    torch.manual_seed(0); m = Ag().to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    pw = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), device=dev); lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt = torch.tensor(X); yt = torch.tensor(y, dtype=torch.float32); rng = np.random.default_rng(0)
    for ep in range(60):
        m.train(); idx = rng.permutation(len(y))
        for b in range(0, len(idx), 32):
            i = idx[b:b + 32]; xb = Xt[i].clone()
            for ax in (2, 3, 4):
                f = torch.rand(len(i)) < 0.5; xb[f] = xb[f].flip(ax)
            xb[:, 0] *= (1 + (torch.rand(len(i), 1, 1, 1) - 0.5) * 0.2)
            loss = lf(m(xb.to(dev)), yt[i].to(dev)); opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def tahmin(ms, X):
    out = []
    for m in ms:
        m.eval(); out.append(torch.sigmoid(m(torch.tensor(X).to(dev))).cpu().numpy())
    return np.mean(out, 0)


def f1(rows, ngt, keep):
    found = set(); fp = 0
    for r, k in zip(rows, keep):
        if not k: continue
        if r["gt_idler"]: found |= {(r["hasta"], i) for i in r["gt_idler"]}
        else: fp += 1
    tp = len(found); fn = ngt - tp
    return 2 * tp / (2 * tp + fp + fn), tp, fp


def main():
    sp = json.load(open(r"D:\amf_deneyler\nnUNet_preprocessed\Dataset501_AMF\splits_final.json"))
    E, ngt = [], 0
    for k in (5, 6):
        for h in sp[k]["val"]:
            r, ng, _ = adaylar(h, os.path.join(OLAS, f"k{k}"), True); E += r; ngt += ng
    X = np.stack([r["x"] for r in E]).astype(np.float32); y = np.array([r["gercek"] for r in E]); g = np.array([r["hasta"] for r in E])
    am = np.array([r["tur"] == "argmax" for r in E])
    print(f"Eğitim örnekleri: {len(E)} ({y.sum()} gerçek); argmax adayları {am.sum()} ({y[am].sum()} gerçek); GT bileşen {ngt}")
    oof = np.zeros(len(E)); ms = []
    for tr, te in GroupKFold(5).split(X, y, g):
        m = egit(X[tr], y[tr]); oof[te] = tahmin([m], X[te]); ms.append(m)
    A = [r for r, b in zip(E, am) if b]; s0 = f1(A, ngt, np.ones(len(A), bool))
    sk = [(f1(A, ngt, oof[am] >= e)[0], -e, e) for e in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    esik = max(sk)[2]; sb = f1(A, ngt, oof[am] >= esik)
    print(f"Eğitim filtresiz: F1 {s0[0]:.3f} TP {s0[1]} YP {s0[2]}; OOF eşik {esik}: F1 {sb[0]:.3f} TP {sb[1]} YP {sb[2]}")
    out = r"D:\amf_deneyler\aday\F7"; os.makedirs(out, exist_ok=True); V = []
    for h in sp[0]["val"]:
        r, ng, (im, a, keep) = adaylar(h, os.path.join(OLAS, "k0"), False)
        b = a.copy(); b[(b == 1) & ~keep] = 0; lp, _ = ndi.label(b == 1, S26)
        if r:
            pr = tahmin(ms, np.stack([q["x"] for q in r]).astype(np.float32))
            for q, pv in zip(r, pr):
                q["olasilik"] = float(pv); q["tutuldu"] = int(pv >= esik)
                if not q["tutuldu"]: b[lp == q["bilesen"]] = 0
                V.append({k: v for k, v in q.items() if k != "x"})
        o = sitk.GetImageFromArray(b.astype(np.uint8)); o.CopyInformation(im); sitk.WriteImage(o, os.path.join(out, f"{h}.nii.gz"), useCompression=True)
    pd.DataFrame(V).to_csv(os.path.join(BASE, "sonuclar", "F7_bilesenler_dogrulama.csv"), index=False)
    subprocess.check_call([sys.executable, os.path.join(BASE, "kod", "05_degerlendir.py"), "F7_kat0", out],
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=os.path.join(BASE, "kod"))


if __name__ == "__main__":
    main()
