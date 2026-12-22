"""62_gorsel_sonuclar_v2.py (54 kopyası; hakem 4 R6): YP sayısı artık satırda gösterilen yarım çeneyle sınırlı
(sol–sağ = kesit ekseni 0, orta nokta n // 2, kapıdaki gibi; bileşen ağırlık merkezinin tarafına göre atanır).
Kilitli test kümesinden niteliksel sonuç şekli (Fig. 6). Salt okuma.
Vaka seçimi (kural): (1) F13–M2 AMF Dice farkının en büyük olduğu hasta; (2) birden fazla AMF bileşeni olan ve M2'nin YP ürettiği hasta;
(3) hiçbir yöntemin AMF bulamadığı hasta (başarısızlık örneği). Hasta kodları şekilde gösterilmez (Case 1–3).
Görüntü: orijinal sagittal kesit, AMF çevresinde kırpılmış; etiketler ±SLAB kesit boyunca izdüşürülerek kontur/dolgu olarak çizilir.
Çıktı: makale/sekiller/Fig6_qualitative.png/.pdf"""
import os
import numpy as np, SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage as ndi

K = "D:/amf_deneyler/kilitli_test"; S26 = np.ones((3, 3, 3), bool)
O = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "makale", "sekiller")
MF_C, AMF_C, FP_C, GT_C = "#2a78d6", "#eb6834", "#e34948", "#ffffff"
rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p))

# (vaka etiketi, hasta, merkez z, merkez (y, x), kırpma yarıçapı, slab yarıçapı, satır başlığı)
SATIR = [("Case 1", "hasta_030", 411, (573, 159), 60, 8, "Case 1, AMF side"),
         ("Case 1", "hasta_030", 290, (575, 157), 60, 14, "Case 1, contralateral side"),
         ("Case 2", "hasta_022", 423, (450, 175), 60, 8, "Case 2, multiple AMF"),
         ("Case 3", "hasta_002", 417, (475, 186), 60, 6, "Case 3, failure")]


def katman(h):
    img = rd(f"{K}/raw/Dataset501_AMF/imagesTr/{h}_0000.nii.gz").astype(np.float32)
    gt = rd(f"{K}/raw/Dataset501_AMF/labelsTr/{h}.nii.gz")
    return img, gt, {"M2": rd(f"{K}/tahmin/M2/{h}.nii.gz"), "F13": rd(f"{K}/F13/{h}.nii.gz")}


def tp_fp(pred, gt):
    lp, n = ndi.label(pred == 1, S26); tp = np.zeros(pred.shape, bool); fp = np.zeros(pred.shape, bool)
    for j, sl in enumerate(ndi.find_objects(lp), 1):
        c = lp[sl] == j
        (tp if (gt[sl][c] == 1).any() else fp)[sl][c] = True
    return tp, fp, n


def main():
    cache = {}; fig, axs = plt.subplots(len(SATIR), 3, figsize=(7.0, 9.6))
    for r, (vaka, h, z, (cy, cx), R, sb, baslik) in enumerate(SATIR):
        if h not in cache:
            img, gt, pr = katman(h); cache = {h: (img, gt, pr, {m: tp_fp(p, gt) for m, p in pr.items()})}
        img, gt, pr, tf = cache[h]
        ys, xs = slice(max(cy - R, 0), cy + R), slice(max(cx - R, 0), cx + R); zs = slice(z - sb, z + sb + 1)
        bg = img[z, ys, xs]; lo, hi = np.percentile(bg, [1, 99.5])
        proj = lambda m: m[zs, ys, xs].any(0)
        gmf, gamf = proj(gt == 2), proj(gt == 1)
        for c, kol in enumerate(["Reference", "M2 (nnU-Net 3D)", "Proposed"]):
            ax = axs[r, c]; ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
            if c == 0:
                if gmf.any(): ax.contour(gmf, [0.5], colors=MF_C, linewidths=1.0)
                if gamf.any(): ax.contour(gamf, [0.5], colors=AMF_C, linewidths=1.2)
            else:
                m = {"Proposed": "F13"}.get(kol.split()[0], kol.split()[0]); p = pr[m]; tp, fp, _ = tf[m]
                for msk, col, a in ((proj(p == 2), MF_C, 0.35), (proj(tp), AMF_C, 0.75), (proj(fp), FP_C, 0.85)):
                    if msk.any(): ax.imshow(np.ma.masked_where(~msk, msk), cmap=ListedColormap([col]), alpha=a, interpolation="nearest")
                if gamf.any(): ax.contour(gamf, [0.5], colors=GT_C, linewidths=0.6, linestyles="dashed")
                # görüş alanı dışındaki YP sayısı (aynı slab dışında veya kırpma dışında)
                lp, _ = ndi.label(fp, S26); dis = 0; n = 0; mid = fp.shape[0] // 2; taraf = z >= mid
                for j, sl in enumerate(ndi.find_objects(lp), 1):
                    zz = np.argwhere(lp[sl] == j) + [s.start for s in sl]; c0 = zz.mean(0)
                    if (c0[0] >= mid) != taraf: continue  # diğer yarım çenedeki YP bu satırda sayılmaz
                    n += 1
                    inside = (zs.start <= c0[0] < zs.stop) and (ys.start <= c0[1] < ys.stop) and (xs.start <= c0[2] < xs.stop)
                    dis += not inside
                lp_all, n_all = ndi.label(fp, S26)
                print(f"{baslik} | {kol}: hemimandible FP={n} (outside view {dis}); patient total FP={n_all}; mid={mid}, z={z}")
                ntp = int(sum((tp[sl] & (gt[sl] == 1)).any() for sl in [slice(None)]))
                txt = f"FP: {n}" + (f" ({dis} outside view)" if dis else "")
                ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=6.5, color="white",
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.55))
            if r == 0: ax.set_title(kol, fontsize=8)
            if c == 0: ax.set_ylabel(baslik, fontsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
        # ölçek çubuğu (voksel)
        ax0 = axs[r, 0]; L = 20 if R <= 60 else 50; H, W = bg.shape
        ax0.plot([W - L - 6, W - 6], [H - 8, H - 8], color="white", lw=2); ax0.text(W - 6 - L / 2, H - 12, f"{L} vox", color="white", fontsize=6, ha="center", va="bottom")
    leg = [Line2D([], [], color=MF_C, lw=1.2, label="Reference MF"), Line2D([], [], color=AMF_C, lw=1.2, label="Reference AMF"),
           Patch(fc=MF_C, alpha=0.35, label="Predicted MF"), Patch(fc=AMF_C, alpha=0.75, label="Predicted AMF overlapping reference"),
           Patch(fc=FP_C, alpha=0.85, label="False-positive AMF component"), Line2D([], [], color="#808080", lw=0.8, ls="--", label="Reference AMF (outline)")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.subplots_adjust(wspace=0.03, hspace=0.06)
    for e in ("png", "pdf"): fig.savefig(os.path.join(O, f"Fig6_qualitative.{e}"), dpi=300, bbox_inches="tight", facecolor="white")
    print("tamam")


if __name__ == "__main__":
    main()
