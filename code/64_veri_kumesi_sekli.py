"""64_veri_kumesi_sekli.py: Veri kümesine genel bakış şekli (yeni Fig. 2). Salt okuma.
(a–c) Üç geliştirme hastasından referans etiketli örnek sagittal kesitler (mental bölgeye kırpılmış; yüz yumuşak dokusu ve hasta kodu yok):
      tek AMF, çoklu AMF, geniş görüş alanı. (d) Bir hastanın MF ve AMF referans etiketlerinin 3B yüzey görünümü.
(e) AMF bileşen hacimlerinin dağılımı (geliştirme ve kilitli test), (f) hasta başına AMF bileşen sayısı.
Bileşen istatistikleri: sonuclar/makale/hakem_ek/D_maske_gt_bilesen.csv (26-bağlantılı referans bileşenleri; tek yöntemin satırları).
Çıktı: makale/sekiller/Fig2_dataset.png/.pdf"""
import os
import numpy as np, pandas as pd, SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

KOD = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(KOD)
O = os.path.join(os.path.dirname(BASE), "makale", "sekiller")
RAW = "D:/amf_deneyler/nnUNet_raw/Dataset501_AMF"
INK, INK2, GRID = "#1d1d1f", "#5a5a60", "#e4e4e7"
MF_C, AMF_C, DEV_C, TEST_C = "#2a78d6", "#eb6834", "#4a4a50", "#e0a100"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
S26 = np.ones((3, 3, 3))


def yukle(h):
    img = sitk.GetArrayFromImage(sitk.ReadImage(f"{RAW}/imagesTr/{h}_0000.nii.gz")).astype(np.float32)
    lab = sitk.GetArrayFromImage(sitk.ReadImage(f"{RAW}/labelsTr/{h}.nii.gz")).astype(np.uint8)
    return img, lab


def ornek_sec(G, bolme):
    # geliştirme hastaları: tek bileşenli (standart FOV), en çok bileşenli (standart FOV), geniş FOV (en az bir bileşen)
    d = G.groupby("hasta").size()
    dev = [h for h in d.index if h in bolme and bolme[h] != "test"]
    fov = set(pd.read_csv(os.path.join(BASE, "bolme", "bolme_tablosu.csv")).query("fov_farkli == 1").hasta)
    tek = sorted(h for h in dev if d[h] == 1 and h not in fov)[0]
    # çoklu: aynı sagittal dilimde (±8 kesit) en çok ayrı AMF bileşeni görünen standart-FOV geliştirme hastası
    best = None
    for h in sorted(h for h in dev if d[h] >= 2 and h not in fov):
        lab = sitk.GetArrayFromImage(sitk.ReadImage(f"{RAW}/labelsTr/{h}.nii.gz"))
        z, n = en_iyi_z(lab); 
        if best is None or n > best[1]: best = (h, n)
    genis = sorted(h for h in dev if h in fov)[0]
    return [(tek, "Single AMF"), (best[0], "Multiple AMF"), (genis, "Wider field of view")]


def en_iyi_z(lab, SB=8):
    # ±SB kesitlik dilimde görünen ayrı AMF bileşeni sayısını en çoklayan sagittal konum (eşitlikte AMF voksel sayısı)
    cc, n = ndi.label(lab == 1, S26)
    if n == 0: return lab.shape[0] // 2, 0
    sl = ndi.find_objects(cc); zr = [(o[0].start, o[0].stop - 1) for o in sl]
    vox = (lab == 1).sum((1, 2)).astype(float); win = np.convolve(vox, np.ones(2 * SB + 1), mode="same")
    zs = np.nonzero(vox > 0)[0]; best = (-1, -1, 0)
    for z in range(max(zs.min() - SB, 0), min(zs.max() + SB + 1, lab.shape[0])):
        k = sum(1 for a, b in zr if b >= z - SB and a <= z + SB)
        if (k, win[z]) > best[:2]: best = (k, win[z], z)
    return best[2], best[0]


def panel_kesit(ax, h, baslik, R=62):
    img, lab = yukle(h)
    # etiketler ±SB sagittal kesit boyunca izdüşümle gösterilir; merkez, bu dilimde en çok ayrı AMF bileşeni görünen konum
    SB = 8; zc, _ = en_iyi_z(lab, SB)
    zs = slice(max(zc - SB, 0), zc + SB + 1)
    sl = img[zc]; pr = lab[zs].max(0)
    ls = np.where((lab[zs] == 1).any(0), 1, np.where((lab[zs] == 2).any(0), 2, 0))
    ys, xs = np.nonzero(ls > 0); cy, cx = int(ys.mean()), int(xs.mean())
    cy = min(max(cy, R), sl.shape[0] - R); cx = min(max(cx, R), sl.shape[1] - R)
    bg = sl[cy - R:cy + R, cx - R:cx + R]; lb = ls[cy - R:cy + R, cx - R:cx + R]
    lo, hi = np.percentile(bg, [1, 99.5])
    ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
    for k, col, a in ((2, MF_C, 0.35), (1, AMF_C, 0.55)):
        m = lb == k
        if m.any():
            ax.imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([col]), alpha=a, interpolation="nearest")
            ax.contour(m, [0.5], colors=col, linewidths=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_edgecolor("#8e8e93"); s.set_linewidth(0.6)
    ax.set_title(baslik, fontsize=7, color=INK, pad=3)
    ax.plot([2 * R - 26, 2 * R - 6], [2 * R - 8, 2 * R - 8], color="white", lw=1.6)
    ax.text(2 * R - 16, 2 * R - 12, "20 vox", color="white", fontsize=5.6, ha="center", va="bottom")
    return lab, zc, cy, cx


def panel_3b(ax, lab, zc, cy, cx, H=45):
    # (b) panelindeki bölgenin MF ve AMF referans etiketleri, yüzey olarak (eşit eksen ölçeği)
    sub = lab[max(zc - H, 0):zc + H, max(cy - H, 0):cy + H, max(cx - H, 0):cx + H]; V = []
    for k, col, a in ((2, MF_C, 0.5), (1, AMF_C, 0.95)):
        m = (sub == k).astype(np.float32)
        if m.sum() < 5: continue
        v, f, _, _ = marching_cubes(np.pad(m, 1), 0.5, step_size=1); V.append(v)
        ax.plot_trisurf(v[:, 0], v[:, 2], -v[:, 1], triangles=f, color=col, alpha=a, linewidth=0, antialiased=True, shade=True)
    V = np.vstack(V); X, Y, Z = V[:, 0], V[:, 2], -V[:, 1]; c = [(X.min() + X.max()) / 2, (Y.min() + Y.max()) / 2, (Z.min() + Z.max()) / 2]
    h = max(np.ptp(X), np.ptp(Y), np.ptp(Z)) / 2 * 0.9
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h); ax.set_zlim(c[2] - h, c[2] + h); ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-58)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.pane.set_visible(False); a.line.set_color((0, 0, 0, 0))
    ax.set_title("3D view of the region in (b)", fontsize=7, color=INK, pad=0)


def main():
    import json
    B = json.load(open(os.path.join(BASE, "bolme", "bolme.json"), encoding="utf-8"))
    bolme = {h: "test" for h in B["test_kilitli"]}; bolme.update({h: "dev" for h in B["gelistirme"]})
    G = pd.read_csv(os.path.join(BASE, "sonuclar", "makale", "hakem_ek", "D_maske_gt_bilesen.csv"))
    G = G[G.yontem == "M2"].drop_duplicates(["hasta", "gt_id"])
    assert len(G) == 95 and (G.kume == "CV").sum() == 75, (len(G), (G.kume == "CV").sum())
    ornek = ornek_sec(G, bolme)

    fig = plt.figure(figsize=(7.2, 5.0))
    xs = [0.015, 0.255, 0.495]
    axs = [fig.add_axes([x, 0.52, 0.225, 0.42]) for x in xs]
    for ax, (h, t), harf in zip(axs, ornek, "abc"):
        out = panel_kesit(ax, h, t)
        fig.text(ax.get_position().x0, 0.965, harf, fontsize=9, weight="bold", color=INK)
        if harf == "b": lab3 = out
    ax3 = fig.add_axes([0.715, 0.47, 0.29, 0.52], projection="3d"); panel_3b(ax3, *lab3)
    fig.text(0.735, 0.965, "d", fontsize=9, weight="bold", color=INK)
    # lejant
    for i, (col, s) in enumerate(((MF_C, "MF (reference)"), (AMF_C, "AMF (reference)"))):
        fig.patches.append(plt.Rectangle((0.24 + i * 0.2, 0.465), 0.014, 0.022, transform=fig.transFigure, fc=col, ec="none"))
        fig.text(0.258 + i * 0.2, 0.476, s, fontsize=6.4, va="center", color=INK2)

    # (e) bileşen hacmi dağılımı
    ax = fig.add_axes([0.075, 0.08, 0.50, 0.32])
    bins = np.logspace(0, np.log10(600), 16)
    for k, col, ad in (("CV", DEV_C, "Development (75 components)"), ("Test", TEST_C, "Locked test (20 components)")):
        v = G[G.kume == k].hacim.values
        if k == "CV":
            ax.hist(v, bins=bins, color=col, alpha=0.85, label=ad, edgecolor="white", linewidth=0.5, histtype="stepfilled")
        else:
            ax.hist(v, bins=bins, color=col, label=ad, linewidth=1.4, histtype="step")
    ax.set_xscale("log"); ax.axvline(50, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.text(52, ax.get_ylim()[1] * 0.93, "50 voxels", fontsize=6, color=INK2, va="top")
    ax.set_xlabel("AMF component volume (voxels, log scale)"); ax.set_ylabel("Number of components")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.2, frameon=False, loc="upper left")
    fig.text(0.015, 0.42, "e", fontsize=9, weight="bold", color=INK)

    # (f) hasta başına bileşen sayısı
    ax = fig.add_axes([0.665, 0.08, 0.32, 0.32])
    n = G.groupby(["hasta"]).size(); grp = pd.Series({h: bolme[h] for h in n.index})
    k = np.arange(1, n.max() + 1); w = 0.38
    for j, (g, col, ad) in enumerate((("dev", DEV_C, "Development (40)"), ("test", TEST_C, "Locked test (10)"))):
        c = [int(((n == kk) & (grp == g)).sum()) for kk in k]
        b = ax.bar(k + (j - 0.5) * w, c, w * 0.92, color=col, label=ad)
        for r, cc in zip(b, c):
            if cc: ax.text(r.get_x() + r.get_width() / 2, cc + 0.3, str(cc), ha="center", fontsize=6, color=INK)
    ax.set_xticks(k); ax.set_xlabel("AMF components per patient"); ax.set_ylabel("Number of patients")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.2, frameon=False, loc="upper right")
    fig.text(0.60, 0.42, "f", fontsize=9, weight="bold", color=INK)

    for e in ("png", "pdf"): fig.savefig(os.path.join(O, f"Fig2_dataset.{e}"), dpi=400, facecolor="white")
    print("örnekler:", ornek)
    print("hacim medyan CV/test:", G[G.kume == "CV"].hacim.median(), G[G.kume == "Test"].hacim.median(),
          "| <=50 vox:", int((G.hacim <= 50).sum()), "| hasta başına:", n.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
