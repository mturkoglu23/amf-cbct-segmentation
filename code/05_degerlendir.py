"""
05_degerlendir.py: kat-dışı (out-of-fold) 3B tahminlerin hasta başına değerlendirmesi (PROTOKOL.md §5).
Kullanım: python 05_degerlendir.py <yontem_kodu> <tahmin_klasoru_1> [<tahmin_klasoru_2> ...]
Tahmin klasörleri: nnU-Net çıktısı (hasta_XXX.nii.gz). Etiketler: Dataset501_AMF/labelsTr.
Çıktı: sonuclar/<yontem>_hasta.csv (hasta başına ölçütler), sonuclar/<yontem>_taraf.csv
"""
import os, sys, glob
from multiprocessing import Pool
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi

RAW = os.environ.get("nnUNet_raw", r"D:\amf_deneyler\nnUNet_raw")
GT = os.path.join(RAW, "Dataset501_AMF", "labelsTr")
OUT = r"C:\Users\user\Desktop\amf_project\deneyler\sonuclar"
TOL = 2.0  # NSD toleransı (voksel)
S26 = ndi.generate_binary_structure(3, 3)


def rd(f): return sitk.GetArrayFromImage(sitk.ReadImage(f))


def crop_pair(a, b, m=8):
    u = a | b
    if not u.any(): return a, b
    idx = np.argwhere(u); lo = np.maximum(idx.min(0) - m, 0); hi = idx.max(0) + m + 1
    s = tuple(slice(l, h) for l, h in zip(lo, hi)); return a[s], b[s]


def surf(x): return x & ~ndi.binary_erosion(x, S26)


def dist_metrics(g, p):
    """HD95 ve NSD (yalnızca ikisi de boş değilse)."""
    if not g.any() or not p.any(): return np.nan, (1.0 if not g.any() and not p.any() else 0.0)
    g, p = crop_pair(g, p, m=int(TOL) + 60)
    sg, sp = surf(g), surf(p)
    dg = ndi.distance_transform_edt(~sg); dp = ndi.distance_transform_edt(~sp)
    a = dp[sg]; b = dg[sp]  # g yüzeyinden p yüzeyine, p yüzeyinden g yüzeyine
    hd95 = max(np.percentile(a, 95), np.percentile(b, 95))
    nsd = ((a <= TOL).sum() + (b <= TOL).sum()) / (len(a) + len(b))
    return float(hd95), float(nsd)


def dice(g, p):
    s = g.sum() + p.sum(); return 1.0 if s == 0 else 2.0 * (g & p).sum() / s


def one(args):
    f, = args
    h = os.path.basename(f).replace(".nii.gz", "")
    P = rd(f); G = rd(os.path.join(GT, h + ".nii.gz")); assert P.shape == G.shape, h
    row = {"hasta": h}
    for c, n in ((1, "amf"), (2, "mf")):
        g, p = G == c, P == c
        row[f"{n}_dice"] = dice(g, p)
        row[f"{n}_hd95"], row[f"{n}_nsd"] = dist_metrics(g, p)
        row[f"{n}_gt_vox"], row[f"{n}_pred_vox"] = int(g.sum()), int(p.sum())
    # AMF nesne düzeyi
    lg, ng = ndi.label(G == 1, S26); lp, npred = ndi.label(P == 1, S26)
    row["amf_gt_bilesen"] = ng
    row["amf_bulunan_bilesen"] = int(sum(((lg == i) & (P == 1)).any() for i in range(1, ng + 1)))
    row["amf_yp_bilesen"] = int(sum(not ((lp == j) & (G == 1)).any() for j in range(1, npred + 1)))
    # taraf düzeyi (eksen 0 = sagittal; orta nokta N/2)
    mid = G.shape[0] // 2; sides = []
    for t, sl in (("A", slice(0, mid)), ("B", slice(mid, None))):
        sides.append({"hasta": h, "taraf": t, "gt_amf": bool((G[sl] == 1).any()), "pred_amf": bool((P[sl] == 1).any())})
    return row, sides


if __name__ == "__main__":
    kod, dirs = sys.argv[1], sys.argv[2:]
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "hasta_*.nii.gz")))
    assert len({os.path.basename(f) for f in files}) == len(files), "aynı hasta birden fazla klasörde"
    with Pool(8) as pool: res = pool.map(one, [(f,) for f in files])
    os.makedirs(OUT, exist_ok=True)
    df = pd.DataFrame([r for r, _ in res]); sd = pd.DataFrame([s for _, ss in res for s in ss])
    df.to_csv(os.path.join(OUT, f"{kod}_hasta.csv"), index=False); sd.to_csv(os.path.join(OUT, f"{kod}_taraf.csv"), index=False)
    tp = (sd.gt_amf & sd.pred_amf).sum(); fn = (sd.gt_amf & ~sd.pred_amf).sum()
    tn = (~sd.gt_amf & ~sd.pred_amf).sum(); fp = (~sd.gt_amf & sd.pred_amf).sum()
    print(f"{kod}: n={len(df)}  AMF Dice {df.amf_dice.mean():.3f}±{df.amf_dice.std():.3f}  MF Dice {df.mf_dice.mean():.3f}±{df.mf_dice.std():.3f}")
    print(f"  AMF bileşen duyarlılığı {df.amf_bulunan_bilesen.sum()}/{df.amf_gt_bilesen.sum()}  YP/hasta {df.amf_yp_bilesen.mean():.2f}")
    print(f"  Taraf: duyarlılık {tp}/{tp + fn}  özgüllük {tn}/{tn + fp}")
