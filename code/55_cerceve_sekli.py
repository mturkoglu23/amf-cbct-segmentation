"""55_cerceve_sekli.py: Önerilen çerçevenin (F13) profesyonel akış şeması — gerçek ara çıktılarla (Fig. 2). Salt okuma.
Örnek: kilitli test kümesinden bir hemimandibula (şekilde hasta kodu yok). Bu tarafta bir uzlaşı bileşeni (kabul)
ve bir uyuşmazlık bileşeni (hakem olasılığı 0,40 → ret) bulunur; değerler sonuclar/kilitli_test/F13_bilesenler.csv ile aynıdır.
Etiketler/olasılıklar ±SLAB sagittal kesit boyunca maksimum izdüşümle gösterilir. Çıktı: makale/sekiller/Fig2_framework.png/.pdf"""
import os, importlib.util
import numpy as np, pandas as pd, SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi

KOD = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(KOD)
O = os.path.join(os.path.dirname(BASE), "makale", "sekiller")
sp = importlib.util.spec_from_file_location("f13", os.path.join(KOD, "35_f13_kat.py")); f13 = importlib.util.module_from_spec(sp); sp.loader.exec_module(f13)
K = "D:/amf_deneyler/kilitli_test"; f13.RAW = f"{K}/raw/Dataset501_AMF"; T = f"{K}/tahmin"
H, Z, CY, CX, R, SB = "hasta_019", 286, 450, 180, 42, 12        # örnek bölge
RG = 75                                                          # kapı panelindeki geniş görünüm
INK, INK2 = "#1f1f1f", "#55534e"; MF_C, AMF_C, CON_C, DIS_C, REJ_C = "#2a78d6", "#eb6834", "#1a9e6e", "#d98a00", "#b23a3a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})


def veri():
    img = sitk.GetArrayFromImage(sitk.ReadImage(f"{f13.RAW}/imagesTr/{H}_0000.nii.gz")).astype(np.float32)
    p4 = np.load(f"{T}/F4/{H}.npz")["probabilities"].astype(np.float16); p1 = np.load(f"{T}/F1/{H}.npz")["probabilities"].astype(np.float16)
    a4, a1 = p4[1], p1[1]; pk = (p4[1] + p4[2] + p1[0]) / 2; pa = (a4 + a1) / 2; del p4, p1
    lab = np.zeros(pk.shape, np.uint8); lab[pk >= 0.5] = 2; lab[(pk >= 0.5) & (pa >= 0.5)] = 1; del pk, pa
    keep, mfc = f13.kapi(lab); lp, n = ndi.label((np.maximum(a4, a1) >= f13.TA) & keep, f13.S26)
    out = sitk.GetArrayFromImage(sitk.ReadImage(f"{K}/F13/{H}.nii.gz"))
    return img, a4, a1, lab, keep, mfc, lp, out


def main():
    # Hakem turu 2, MIN-2: görüntü panelleri büyütüldü; kapı etiketi beyaz kutuda; B oku panelin sol kenarında biter;
    # kapı panelinin kırpma penceresi yukarı kaydırıldı (alt kenardaki görüntü dışı siyah bant görünmez).
    img, a4, a1, lab, keep, mfc, lp, out = veri()
    C = pd.read_csv(os.path.join(BASE, "sonuclar", "kilitli_test", "F13_bilesenler.csv")); C = C[C.hasta == H].set_index("bilesen")
    zs = slice(Z - SB, Z + SB + 1); CYW = CY - 25                    # geniş görünümün merkezi (yukarı kaydırılmış)
    def crop(a, r=R, proj=True, f=np.max, cy=CY):
        ys, xs = slice(cy - r, cy + r), slice(CX - r, CX + r)
        return f(a[zs, ys, xs], axis=0) if proj else a[Z, ys, xs]
    bg = crop(img, proj=False); lo, hi = np.percentile(bg, [1, 99.5]); bgw = crop(img, RG, proj=False, cy=CYW); low, hiw = np.percentile(bgw, [1, 99.5])

    fig = plt.figure(figsize=(7.4, 4.5)); tr = fig.transFigure
    def band(x0, x1, title, col):
        fig.patches.append(FancyBboxPatch((x0, 0.03), x1 - x0, 0.88, boxstyle="round,pad=0.004,rounding_size=0.012", transform=tr, fc=col, ec="none", zorder=-5))
        fig.text((x0 + x1) / 2, 0.965, title, ha="center", va="center", fontsize=7.4, weight="bold", color=INK, linespacing=1.2)
    band(0.005, 0.125, "Input\n ", "#f3f3f1"); band(0.135, 0.375, "Stage 1\nComplementary segmentation", "#eef4fc")
    band(0.385, 0.665, "Stage 2\nFusion and anatomical gate", "#f1f7f3"); band(0.675, 0.995, "Stage 3\nConsensus and arbitration", "#fdf6ec")

    def thumb(x, y, w, h):
        ax = fig.add_axes([x, y, w, h]); ax.set_zorder(10); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_edgecolor("#9a9890"); s.set_linewidth(0.6)
        return ax
    def cap(x, y, s, w=None, **k): fig.text(x, y, s, ha="center", va="top", fontsize=6.3, color=INK2, linespacing=1.3, **k)
    def arrow(p, q, rad=0.0, col=INK2):
        fig.patches.append(FancyArrowPatch(p, q, transform=tr, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=col, connectionstyle=f"arc3,rad={rad}", zorder=5))
    def over(ax, m, col, a):
        if m.any(): ax.imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([col]), alpha=a, interpolation="nearest")

    # Girdi
    ax = thumb(0.012, 0.415, 0.106, 0.174); ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi); cap(0.065, 0.40, "CBCT volume\n(sagittal view,\nz-scored)")
    # Aşama 1 (görüntü üstte başlık, altta açıklama)
    for i, (prob, ad, alt) in enumerate(((a4, "Network A", "AMF probability; softmax output,\nDice + CE loss + component\nMIL term (λ = 0.05)"),
                                         (a1, "Network B", "AMF probability; region-based\noutput (MF ∪ AMF; AMF),\nBCE + Dice loss"))):
        y = 0.60 - i * 0.42
        ax = thumb(0.1775, y, 0.155, 0.255); ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi)
        pr = crop(prob.astype(np.float32)); ax.imshow(np.ma.masked_where(pr < 0.05, pr), cmap="inferno", vmin=0, vmax=1, alpha=0.85)
        fig.text(0.255, y + 0.262, f"{ad}: nnU-Net 3D", fontsize=7, weight="bold", color=INK, ha="center", va="bottom")
        fig.text(0.255, y - 0.012, alt, fontsize=6.1, color=INK2, ha="center", va="top", linespacing=1.3)
        arrow((0.120, 0.50), (0.1755, y + 0.128))
    # Aşama 2: füzyon + kapı (geniş görünüm)
    ax = thumb(0.427, 0.545, 0.196, 0.322); ax.imshow(bgw, cmap="gray", vmin=low, vmax=hiw)
    lw_ = crop(lab, RG, cy=CYW); over(ax, lw_ == 2, MF_C, 0.55); over(ax, lw_ == 1, AMF_C, 0.85)
    c = mfc[0]; gy, gx = c[1] - (CYW - RG), c[2] - (CX - RG)
    ax.add_patch(Rectangle((gx - 48, gy - 48), 96, 96, fill=False, ec="#1b4f9c", lw=1.0, ls=(0, (3, 2))))
    ax.text(gx - 44, gy - 44, "MF gate (R = 48 vox)", color="#1b4f9c", fontsize=5.8, va="top", weight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92))
    cap(0.530, 0.532, "Probability averaging\n(threshold 0.5); AMF restricted\nto a cube around the predicted\nMF of each hemimandible")
    arrow((0.335, 0.728), (0.425, 0.728)); arrow((0.335, 0.31), (0.425, 0.60), rad=0.25)
    # Aşama 2: adaylar
    ax = thumb(0.4575, 0.105, 0.135, 0.222); ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi)
    lpc = crop(lp)
    for b in np.unique(lpc[lpc > 0]):
        col = CON_C if C.loc[b, "uzlasi"] == 1 else DIS_C; m = lpc == b
        over(ax, m, col, 0.9); ys_, xs_ = np.argwhere(m).mean(0)
        ax.text(xs_ + 5, ys_ - 4, "consensus" if col == CON_C else "disagreement", color=col, fontsize=5.6, weight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    cap(0.525, 0.095, "Candidates: max(A, B) ≥ 0.3, 26-connected", )
    arrow((0.525, 0.408), (0.525, 0.335))
    # Aşama 3: karar
    def kutu(x, y, w, h, s, ec, fc="white", bold=False):
        fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01", transform=tr, fc=fc, ec=ec, lw=0.9, zorder=3))
        fig.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=5.9, color=INK, weight="bold" if bold else "normal", zorder=4, linespacing=1.3)
    kon = C[C.uzlasi == 1].iloc[0]; dis = C[C.uzlasi == 0].iloc[0]
    kutu(0.684, 0.50, 0.138, 0.13, "Consensus component\nboth networks ≥ 0.5\n→ accepted", CON_C, "#eaf6f0")
    kutu(0.684, 0.15, 0.138, 0.29, "Random-forest arbiter\n(500 trees, trained on\nout-of-fold candidates)\n\n14 features:\nvolume, A and B\nprobabilities, distance\nto MF, extents,\nelongation, intensity,\ncandidates per side", DIS_C, "#fdf1df")
    fig.text(0.753, 0.135, f"disagreement component:\np = {dis.olasilik:.2f} < 0.5 → rejected", linespacing=1.25, fontsize=5.8, color=REJ_C, ha="center", va="top")
    arrow((0.595, 0.26), (0.682, 0.55), rad=0.15, col=CON_C); arrow((0.595, 0.17), (0.682, 0.27), col=DIS_C)
    # çıktı
    ax = thumb(0.838, 0.42, 0.153, 0.252); ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi)
    oc = crop(out); over(ax, oc == 2, MF_C, 0.5); over(ax, oc == 1, AMF_C, 0.9)
    fig.text(0.9145, 0.69, "Output", fontsize=7, weight="bold", ha="center", color=INK)
    fig.text(0.9145, 0.405, "AMF: accepted\ncomponents;\nMF: fused prediction", ha="center", va="top", fontsize=6.0, color=INK2, linespacing=1.3)
    arrow((0.824, 0.565), (0.836, 0.565), col=CON_C); arrow((0.824, 0.32), (0.836, 0.45), col=DIS_C)
    # lejant
    for i, (col, s) in enumerate(((MF_C, "MF"), (AMF_C, "AMF"), (CON_C, "consensus"), (DIS_C, "disagreement"))):
        x = 0.85; y = 0.27 - i * 0.035
        fig.patches.append(Rectangle((x, y), 0.012, 0.022, transform=tr, fc=col, ec="none", zorder=4))
        fig.text(x + 0.016, y + 0.011, s, fontsize=5.6, va="center", color=INK2)
    for e in ("png", "pdf"): fig.savefig(os.path.join(O, f"Fig2_framework.{e}"), dpi=300, facecolor="white")
    print("tamam; uzlaşı p", kon.olasilik, "uyuşmazlık p", dis.olasilik)


if __name__ == "__main__":
    main()
