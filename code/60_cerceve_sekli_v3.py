"""60_cerceve_sekli_v3.py: Önerilen çerçevenin (F13) yeniden tasarlanmış akış şeması (Fig. 2). Salt okuma.
55_cerceve_sekli.py ile aynı örnek ve aynı gerçek ara çıktılar (kilitli test, bir hemimandibula; hasta kodu şekilde yok).
Tasarım: soldan sağa ızgara düzeni, yalnız dik açılı (ortogonal) oklar, kesişen ok yok; birleşme/ayrılma noktaları açıkça
gösterilir; MF yolu (füzyon -> çıktı) ayrı kesikli hatla. Ayrıntılı açıklama şekil altyazısındadır.
Çıktı: makale/sekiller/Fig2_framework.png/.pdf (önceki sürüm Fig2_framework_v2_onceki.* olarak yedeklendi)."""
import os, importlib.util
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.path import Path
from matplotlib.colors import ListedColormap

KOD = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(KOD)
O = os.path.join(os.path.dirname(BASE), "makale", "sekiller")
sp = importlib.util.spec_from_file_location("s55", os.path.join(KOD, "55_cerceve_sekli.py")); s55 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s55)
H, Z, CY, CX, R, SB, RG = s55.H, s55.Z, s55.CY, s55.CX, s55.R, s55.SB, s55.RG

INK, INK2, LINE = "#1d1d1f", "#5a5a60", "#3c3c43"
MF_C, AMF_C, CON_C, DIS_C, REJ_C, GATE_C = "#2a78d6", "#eb6834", "#1a9e6e", "#d98a00", "#b23a3a", "#1b4f9c"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 6.5})
W, HH = 7.4, 4.05                                     # şekil boyutu (inç); tüm yerleşim inç koordinatında


def main():
    img, a4, a1, lab, keep, mfc, lp, out = s55.veri()
    C = pd.read_csv(os.path.join(BASE, "sonuclar", "kilitli_test", "F13_bilesenler.csv")); C = C[C.hasta == H].set_index("bilesen")
    dis = C[C.uzlasi == 0].iloc[0]
    zs = slice(Z - SB, Z + SB + 1); CYW = CY - 25

    def crop(a, r=R, proj=True, cy=CY):
        ys, xs = slice(cy - r, cy + r), slice(CX - r, CX + r)
        return np.max(a[zs, ys, xs], axis=0) if proj else a[Z, ys, xs]
    bg = crop(img, proj=False); lo, hi = np.percentile(bg, [1, 99.5])
    bgw = crop(img, RG, proj=False, cy=CYW); low, hiw = np.percentile(bgw, [1, 99.5])

    fig = plt.figure(figsize=(W, HH))
    L = fig.add_axes([0, 0, 1, 1]); L.set_xlim(0, W); L.set_ylim(0, HH); L.axis("off"); L.set_zorder(1)

    # ---------- yardımcılar ----------
    def thumb(x, y, s):
        ax = fig.add_axes([x / W, y / HH, s / W, s / HH]); ax.set_zorder(5); ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values(): sp_.set_edgecolor("#8e8e93"); sp_.set_linewidth(0.6)
        return ax

    def over(ax, m, col, a):
        if m.any(): ax.imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([col]), alpha=a, interpolation="nearest")

    def ok(pts, col=LINE, lw=0.9, ls="-", head=True):
        L.add_patch(FancyArrowPatch(path=Path(pts), arrowstyle="-|>" if head else "-", mutation_scale=7.5, lw=lw,
                                    color=col, linestyle=ls, joinstyle="miter", capstyle="butt", zorder=3))

    def nokta(x, y, col=LINE): L.add_patch(Circle((x, y), 0.028, fc=col, ec="none", zorder=4))

    def kutu(x, y, w, h, ec, fc, zorder=2):
        L.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.8, zorder=zorder))

    def yaz(x, y, s, size=6.3, col=INK2, w="normal", ha="center", va="center", **k):
        L.text(x, y, s, fontsize=size, color=col, weight=w, ha=ha, va=va, linespacing=1.25, zorder=6, **k)

    # ---------- aşama bantları ----------
    BT, BB = 3.66, 0.08
    for x0, x1, t1, t2, fc in ((0.04, 1.02, "Input", "", "#f2f2f0"), (1.07, 2.50, "Stage 1", "Complementary segmentation", "#edf3fb"),
                               (2.55, 4.28, "Stage 2", "Fusion and anatomical gate", "#eef6f1"), (4.33, 7.36, "Stage 3", "Consensus and arbitration", "#fcf5ea")):
        kutu(x0, BB, x1 - x0, BT - BB, "none", fc, zorder=0)
        yaz((x0 + x1) / 2, 3.92, t1, 7.4, INK, "bold"); yaz((x0 + x1) / 2, 3.77, t2, 6.6, INK2)

    # ---------- girdi ----------
    YA, YB = 2.95, 1.30; YM = (YA + YB) / 2
    s0 = 0.82; ax = thumb(0.12, YM - s0 / 2, s0); ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi)
    yaz(0.53, YM - s0 / 2 - 0.10, "CBCT volume", 6.6, INK, "bold", va="top"); yaz(0.53, YM - s0 / 2 - 0.25, "sagittal view,\nz-score normalized", va="top")

    # ---------- aşama 1 ----------
    s1, X1 = 1.0, 1.30
    for prob, y, ad, alt1, alt2 in ((a4, YA, "Network A", "softmax output (MF, AMF)", "Dice + CE + component MIL\nterm (λ = 0.05)"),
                                    (a1, YB, "Network B", "region-based output\n(MF ∪ AMF; AMF)", "BCE + Dice loss")):
        ax = thumb(X1, y - s1 / 2, s1); ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi)
        pr = crop(prob.astype(np.float32)); ax.imshow(np.ma.masked_where(pr < 0.05, pr), cmap="inferno", vmin=0, vmax=1, alpha=0.9)
        yaz(X1 + s1 / 2, y + s1 / 2 + 0.08, f"{ad} · nnU-Net 3D", 6.8, INK, "bold")
        yaz(X1 + s1 / 2, y - s1 / 2 - 0.05, alt1 + "\n" + alt2, 5.9, va="top")
    # girdi -> A, B (ayrılma)
    xj = 1.17; ok([(0.94, YM), (xj, YM)], head=False); nokta(xj, YM)
    ok([(xj, YM), (xj, YA), (X1 - 0.01, YA)]); ok([(xj, YM), (xj, YB), (X1 - 0.01, YB)])

    # ---------- aşama 2 ----------
    sF, XF = 1.0, 2.93; XC = XF + sF / 2
    # ortalama düğümü
    mx, mw, mh = 2.70, 0.30, 0.17
    kutu(mx - mw / 2, YA - mh / 2, mw, mh, LINE, "white", zorder=4); yaz(mx, YA, "mean", 6.0, INK, "bold")
    ok([(X1 + s1 + 0.01, YA), (mx - mw / 2 - 0.005, YA)])
    # A ve B olasılıkları ortak hatla hem ortalamaya hem aday çıkarımına gider (adaylar ayrı haritalardan: max(A, B))
    xb = 2.42; ok([(xb, YA), (xb, YB)], head=False); nokta(xb, YA); nokta(xb, YB)
    ok([(X1 + s1 + 0.01, YB), (XF - 0.01, YB)])
    L.text(xb + 0.05, YM, "A and B probabilities", fontsize=5.4, color=INK2, rotation=90, ha="left", va="center", zorder=6)
    ok([(mx + mw / 2, YA), (XF - 0.01, YA)])
    # füzyon + kapı (geniş görünüm)
    ax = thumb(XF, YA - sF / 2, sF); ax.imshow(bgw, cmap="gray", vmin=low, vmax=hiw)
    lw_ = crop(lab, RG, cy=CYW); over(ax, lw_ == 2, MF_C, 0.6); over(ax, lw_ == 1, AMF_C, 0.9)
    c = mfc[0]; gy, gx = c[1] - (CYW - RG), c[2] - (CX - RG)
    ax.add_patch(Rectangle((gx - 48, gy - 48), 96, 96, fill=False, ec=GATE_C, lw=0.9, ls=(0, (3, 2))))
    ax.text(gx - 45, gy - 45, "MF gate", color=GATE_C, fontsize=5.4, va="top", weight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    yaz(XC, YA - sF / 2 - 0.05, "fused MF and AMF labels;\ngate: ±48 voxels around MF", 5.9, va="top")
    # adaylar
    sC = 1.0; ax = thumb(XF, YB - sC / 2, sC); ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi)
    lpc = crop(lp)
    for b in np.unique(lpc[lpc > 0]): over(ax, lpc == b, CON_C if C.loc[b, "uzlasi"] == 1 else DIS_C, 0.95)
    yaz(XC, YB - sC / 2 - 0.05, "AMF candidates: max(A, B) ≥ 0.3\ninside the gate, 26-connected", 5.9, va="top")
    ok([(XC, YA - sF / 2 - 0.32), (XC, YB + sC / 2 + 0.01)], col=GATE_C)
    yaz(XC + 0.05, YB + sC / 2 + 0.15, "gate", 5.8, GATE_C, "bold", ha="left")

    # ---------- aşama 3 ----------
    xs = 4.13; ok([(XF + sC + 0.01, YB), (xs, YB)], head=False); nokta(xs, YB)
    BX, BW = 4.50, 1.22
    # uzlaşı kutusu
    YK = 2.80; kh = 0.62
    kutu(BX, YK - kh / 2, BW, kh, CON_C, "#e8f5ee", zorder=2)
    yaz(BX + BW / 2, YK + 0.15, "Consensus component", 6.4, INK, "bold"); yaz(BX + BW / 2, YK - 0.07, "A ≥ 0.5 and B ≥ 0.5\n→ accepted", 6.0, INK2)
    ok([(xs, YB), (xs, YK), (BX - 0.01, YK)], col=CON_C)
    # hakem kutusu
    rh = 1.06; ry = YB - 0.42
    kutu(BX, ry, BW, rh, DIS_C, "#fdf0dc", zorder=2)
    yaz(BX + BW / 2, ry + rh - 0.14, "Disagreement component", 6.4, INK, "bold")
    yaz(BX + BW / 2, ry + rh / 2 - 0.04, "random-forest arbiter\n500 trees, 14 features;\ntrained on out-of-fold\ncandidates", 5.9, INK2)
    ok([(xs, YB), (BX - 0.01, YB)], col=DIS_C)
    # ret yolu
    ok([(BX + BW / 2, ry - 0.005), (BX + BW / 2, 0.36)], col=REJ_C)
    yaz(BX + BW / 2 + 0.06, ry - 0.13, "p < 0.5", 5.8, REJ_C, ha="left")
    yaz(BX + BW / 2, 0.27, f"rejected  (example: p = {dis.olasilik:.2f})", 5.8, REJ_C)
    # birleşme -> çıktı
    sO, XO = 1.06, 6.14; YO = YM; xm = 5.92
    ok([(BX + BW, YK), (xm, YK), (xm, YO)], col=CON_C, head=False)
    ok([(BX + BW, YB + 0.20), (xm, YB + 0.20), (xm, YO)], col=DIS_C, head=False)
    yaz(BX + BW + 0.03, YB + 0.10, "p ≥ 0.5", 5.8, DIS_C, ha="left")
    nokta(xm, YO); ok([(xm, YO), (XO - 0.01, YO)])
    ax = thumb(XO, YO - sO / 2, sO); ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi)
    oc = crop(out); over(ax, oc == 2, MF_C, 0.55); over(ax, oc == 1, AMF_C, 0.95)
    yaz(XO + sO / 2, YO - sO / 2 - 0.08, "Output", 6.8, INK, "bold", va="top")
    yaz(XO + sO / 2, YO - sO / 2 - 0.23, "AMF: accepted components\nMF: fused label", 5.9, va="top")
    # MF yolu (füzyon -> çıktı), kesikli, bantların üstünde ayrı ray
    yr = 3.56; xo = XO + sO / 2
    ok([(XC, YA + sF / 2), (XC, yr), (xo, yr), (xo, YO + sO / 2 + 0.12)], col=MF_C, lw=0.85, ls=(0, (3, 1.6)), head=False)
    ok([(xo, YO + sO / 2 + 0.13), (xo, YO + sO / 2 + 0.01)], col=MF_C, lw=0.85)
    yaz(5.15, yr - 0.07, "MF label of the fused prediction", 5.7, MF_C, va="top")

    # ---------- lejant ----------
    lx, ly = 6.12, 0.98
    for i, (col, s) in enumerate(((MF_C, "MF"), (AMF_C, "AMF"), (CON_C, "consensus candidate"), (DIS_C, "disagreement candidate"))):
        y = ly - i * 0.15; L.add_patch(Rectangle((lx, y - 0.045), 0.09, 0.09, fc=col, ec="none", zorder=4)); yaz(lx + 0.13, y, s, 5.8, ha="left")
    y = ly - 4 * 0.15; grad = np.linspace(0, 1, 64)[None, :]
    L.imshow(grad, cmap="inferno", extent=(lx, lx + 0.32, y - 0.045, y + 0.045), aspect="auto", zorder=4)
    yaz(lx + 0.36, y, "AMF probability 0–1", 5.8, ha="left")
    L.set_xlim(0, W); L.set_ylim(0, HH)

    for e in ("png", "pdf"): fig.savefig(os.path.join(O, f"Fig2_framework.{e}"), dpi=400, facecolor="white")
    print("tamam; uyuşmazlık p", dis.olasilik)


if __name__ == "__main__":
    main()
