"""49_makale_sekilleri.py: Makale şekilleri (salt okuma; sonuç CSV'leri ve nnU-Net eğitim logları). Hasta görüntüsü kullanılmaz.
Çıktı: makale/sekiller/Fig{1..5}.png (300 dpi) ve .pdf
Renkler: dataviz referans paletinin ilk 4 kategorik yuvası (doğrulandı; kontrast uyarısı için doğrudan etiket/şekil kodlaması kullanıldı)."""
import os, re, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, Polygon, FancyArrowPatch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = os.path.join(BASE, "sonuclar")
O = os.path.join(os.path.dirname(BASE), "makale", "sekiller"); os.makedirs(O, exist_ok=True)
C = {"F13": "#2a78d6", "M2": "#eb6834", "M1": "#1baf7a", "M8": "#eda100"}
MK = {"F13": "o", "M2": "s", "M1": "^", "M8": "D"}
AD = {"F13": "Proposed", "M1": "M1 nnU-Net 2D", "M2": "M2 nnU-Net 3D", "M8": "M8 ResEnc-M"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "savefig.dpi": 300})


def kaydet(fig, ad):
    for e in ("png", "pdf"): fig.savefig(os.path.join(O, f"{ad}.{e}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cv(m):
    f = lambda k: "F13UR_kat0_hasta.csv" if (m == "F13U" and k == 0) else f"{m}_kat{k}_hasta.csv"
    return pd.concat([pd.read_csv(os.path.join(S, f(k))) for k in range(5)]).set_index("hasta").sort_index()


# ---------- Fig 1: problem şeması (çizim; hasta görüntüsü değil) ----------
def fig1():
    # Hakem turu 2, MIN-3: kanal çizgisi MF elipsinin kenarında biter (yazının üzerinden geçmez); kapı karesi diş kronlarıyla çakışmaz
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    mand = np.array([[0.3, 1.3], [0.7, 2.7], [1.5, 3.0], [7.2, 3.0], [7.9, 3.3], [8.3, 5.3], [9.2, 5.3], [9.4, 2.6], [8.9, 0.6], [1.1, 0.5]])
    ax.add_patch(Polygon(mand, closed=True, fc="#f0efec", ec=INK2, lw=0.8))
    for x in np.arange(1.3, 7.0, 0.72):
        ax.add_patch(FancyBboxPatch((x, 3.0), 0.5, 0.8, boxstyle="round,pad=0,rounding_size=0.12", fc="white", ec=INK2, lw=0.6))
    MX, MY, G = 3.6, 1.85, 1.08                                   # MF merkezi ve kapı yarı genişliği (çizim birimi)
    t = np.linspace(0, 1, 100); x0, y0, x1, y1 = 8.7, 3.6, MX + 0.39, MY + 0.04
    cx = x0 + (x1 - x0) * t; cy = y0 + (y1 - y0 - 0.45) * t + 0.45 * t ** 2
    ax.plot(cx, cy, color=INK2, lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax.text(6.55, 2.2, "mandibular canal", color=INK2, fontsize=7, rotation=20, ha="center", va="center", rotation_mode="anchor")
    ax.add_patch(Ellipse((MX, MY), 0.75, 0.5, fc="#cde2fb", ec=C["F13"], lw=1.2, zorder=3))
    ax.text(MX, MY, "MF", ha="center", va="center", fontsize=7.5, color=INK, zorder=4)
    for (x, y, r) in ((MX + 0.62, MY - 0.33, 0.13), (MX - 0.55, MY + 0.4, 0.09)):
        ax.add_patch(Ellipse((x, y), 2 * r, 2 * r, fc="#ec835a", ec=INK, lw=0.6, zorder=3))
    ax.annotate("AMF", (MX + 0.70, MY - 0.42), (MX + 1.45, MY - 0.95), fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.annotate("AMF", (MX - 0.62, MY + 0.42), (MX - 2.1, MY + 0.3), fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.add_patch(Rectangle((MX - G, MY - G), 2 * G, 2 * G, fill=False, ec=C["F13"], lw=1.0, ls=(0, (2, 2)), zorder=2))
    ax.text(MX - G, 0.05, "MF gate: cube of half-width R = 48 voxels around the predicted MF", fontsize=7, color=C["F13"])
    ax.set_xlim(0, 9.8); ax.set_ylim(-0.1, 5.5); ax.set_aspect("equal"); ax.axis("off")
    kaydet(fig, "Fig1_problem_schematic")


# ---------- Fig 2: F13 akış şeması ----------
def kutu(ax, x, y, w, h, metin, fc="#ffffff", ec=INK2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", fontsize=6.1, color=INK, weight="bold" if bold else "normal", linespacing=1.35)


def ok(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.8, shrinkA=0, shrinkB=0))


def fig2():
    # Hakem MIN-7: kutular genişletildi; adaylar ağların ayrı olasılıklarından (A ve B'den doğrudan oklar), kapı füzyon MF'sinden
    fig, ax = plt.subplots(figsize=(9.6, 4.3)); ax.set_xlim(0, 24); ax.set_ylim(0, 10.0); ax.axis("off")
    kutu(ax, 0.1, 4.2, 2.3, 1.5, "CBCT volume\n(z-scored)")
    kutu(ax, 3.0, 6.3, 4.9, 2.6, "Network A\nnnU-Net 3D (softmax)\nDice + CE loss\n+ component MIL term\n(λ = 0.05)", fc="#e8f1fc", ec=C["F13"])
    kutu(ax, 3.0, 0.9, 4.9, 2.6, "Network B\nnnU-Net 3D, region-based\nregions: MF ∪ AMF, and AMF\nsigmoid, BCE + Dice loss", fc="#e8f1fc", ec=C["F13"])
    ok(ax, (2.4, 4.95), (3.0, 7.6)); ok(ax, (2.4, 4.95), (3.0, 2.2))
    kutu(ax, 8.8, 6.6, 3.9, 2.0, "Probability fusion\n(average of A and B,\nthreshold 0.5)")
    ok(ax, (7.9, 7.6), (8.8, 7.6)); ok(ax, (7.9, 3.0), (9.6, 6.6))
    kutu(ax, 13.2, 6.6, 4.3, 2.0, "MF gate: cube, R = 48 vox,\naround the MF of the\nfused prediction\n(per hemimandible)")
    ok(ax, (12.7, 7.6), (13.2, 7.6))
    kutu(ax, 10.6, 0.9, 6.7, 2.6, "AMF candidates:\n26-connected components of\nmax(p_A, q_B) ≥ 0.3 inside the gate\n(separate probabilities of A and B)")
    ok(ax, (15.35, 6.6), (15.35, 3.5)); ok(ax, (7.9, 6.6), (10.6, 3.1)); ok(ax, (7.9, 1.6), (10.6, 1.6))
    kutu(ax, 18.0, 5.0, 5.0, 2.2, "Consensus component\n(both networks ≥ 0.5\nin the component)\n→ accepted", fc="#eef7f1", ec="#1baf7a")
    kutu(ax, 18.0, 0.2, 5.9, 3.9, "Disagreement component\n→ random-forest arbiter\n(14 features: volume, probabilities,\ndistance to MF, extents, intensity);\naccepted if p ≥ 0.5; trained on\nout-of-fold candidates", fc="#fdf3e6", ec="#eda100")
    ok(ax, (17.3, 2.6), (18.0, 5.6)); ok(ax, (17.3, 1.8), (18.0, 1.8))
    kutu(ax, 18.0, 8.3, 5.9, 1.5, "Output: AMF = accepted components;\nMF from the fused prediction", bold=True)
    ok(ax, (20.5, 7.2), (20.5, 8.3)); ok(ax, (23.5, 4.1), (23.5, 8.3))
    kaydet(fig, "Fig2_framework")


# ---------- Fig 3: hasta bazında AMF Dice (5 kat, eşleşmiş) ----------
def fig3():
    R = {m: cv(m) for m in ("F13", "M1", "M2", "M8")}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    for ax, ref in zip(axs, ("M1", "M2", "M8")):
        a, b = R["F13"].amf_dice, R[ref].amf_dice.loc[R["F13"].index]
        for i in a.index:
            col = C["F13"] if a[i] > b[i] else (C[ref] if a[i] < b[i] else "#b8b7b1")
            ax.plot([0, 1], [b[i], a[i]], color=col, lw=0.7, alpha=0.8)
        ax.scatter(np.zeros(len(b)), b, s=10, color=C[ref], marker=MK[ref], zorder=3, edgecolor="white", linewidth=0.4)
        ax.scatter(np.ones(len(a)), a, s=10, color=C["F13"], marker=MK["F13"], zorder=3, edgecolor="white", linewidth=0.4)
        ax.plot([-0.12, 0.12], [b.mean()] * 2, color=INK, lw=1.6); ax.plot([0.88, 1.12], [a.mean()] * 2, color=INK, lw=1.6)
        iyi, kotu = int((a > b).sum()), int((a < b).sum())
        ax.set_xticks([0, 1]); ax.set_xticklabels([AD[ref], "Proposed"], fontsize=7); ax.set_xlim(-0.35, 1.35)
        ax.set_title(f"Proposed better {iyi}, worse {kotu}, tied {40 - iyi - kotu}", fontsize=7, color=INK2)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    axs[0].set_ylabel("AMF Dice (per patient)")
    fig.suptitle("Five-fold cross-validation, 40 development patients (black bars = means)", fontsize=8, x=0.02, ha="left")
    fig.tight_layout(); kaydet(fig, "Fig3_paired_dice_cv")


# ---------- Fig 4: eğitim eğrileri (AMF sözde Dice) ----------
def egri(fd, idx):
    vals = {}
    for lg in sorted(glob.glob(f"{fd}/training_log_*.txt")):
        ep = None
        for line in open(lg, encoding="utf-8", errors="ignore"):
            m = re.search(r"Epoch (\d+)", line)
            if m: ep = int(m.group(1))
            m = re.search(r"Pseudo dice (\[.*\])", line)
            if m and ep is not None: vals[ep] = [float(x) for x in re.findall(r"float32\(([^)]+)\)", m.group(1))][idx]
    e = sorted(vals); return np.array(e), np.array([vals[k] for k in e])


def fig4():
    R = "D:/amf_deneyler/nnUNet_results"
    gr = [("No component MIL term", [("M1 nnU-Net 2D", "Dataset501_AMF/AMF_nnUNet__nnUNetPlans__2d", 0, C["M1"]),
                                      ("M2 nnU-Net 3D", "Dataset501_AMF/AMF_nnUNet__nnUNetPlans__3d_fullres", 0, C["M2"]),
                                      ("M8 ResEnc-M", "Dataset501_AMF/AMF_nnUNet__nnUNetResEncUNetMPlans__3d_fullres", 0, C["M8"]),
                                      ("Network B (region-based)", "Dataset505_AMFFK/AMF_nnUNet__nnUNetPlans__3d_fullres", 1, "#6250d6")]),
          ("With component MIL term", [("Network A", "Dataset501_AMF/AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres", 0, C["F13"]),
                                        ("Region-based + MIL (MIL-B)", "Dataset505_AMFFK/AMF_nnUNet_MIL005__nnUNetPlans__3d_fullres", 1, "#e87ba4")])]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, (bas, lst) in zip(axs, gr):
        for ad, yol, idx, col in lst:
            for k in range(5):
                e, v = egri(f"{R}/{yol}/fold_{k}", idx)
                if len(v) == 0: continue
                v = pd.Series(v).rolling(5, min_periods=1).mean().values
                ax.plot(e + 1, v, color=col, lw=1.0, alpha=0.9, label=ad if k == 0 else None)
        ax.set_title(bas, fontsize=8, color=INK, loc="left"); ax.set_xlabel("Epoch"); ax.set_xlim(0, 252); ax.set_ylim(-0.02, 0.7)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    axs[0].set_ylabel("AMF pseudo-Dice (internal validation,\n5-epoch moving average)")
    # Hakem turu 2, MIN-4: dipnot göstergelerin hemen altına alındı (aradaki boş bant kaldırıldı)
    fig.tight_layout(); fig.canvas.draw(); inv = fig.transFigure.inverted()
    alt = min(inv.transform_bbox(ax.get_legend().get_window_extent()).y0 for ax in axs)
    fig.text(0.02, alt - 0.03, "Outer-fold runs only (5 per network). Collapsed runs end at 0. Inner-split runs of network B (6 of 10 collapsed) and network A (0 of 10) are not shown.", fontsize=6.5, color=INK2, va="top")
    kaydet(fig, "Fig4_training_curves")


# ---------- Fig 5: kilitli test ----------
def fig5():
    # Hakem turu 2, MIN-4: sol panele M2-G ve A-G (post hoc), sağ panele post hoc F13 vs M2-G satırı eklendi. Değerler dosyalardan okunur.
    T = pd.read_csv(os.path.join(S, "kilitli_test", "ozet.csv"), index_col=0)
    NA = pd.read_csv(os.path.join(S, "makale", "hakem_ek", "D_networkA.csv")); ag = NA[(NA.kume == "Test") & (NA.yontem == "A-G")].iloc[0]
    PH = pd.read_csv(os.path.join(S, "makale", "hakem_ek", "A_karsilastirmalar.csv")); ph = PH[(PH.kume == "Test, 10") & (PH.karsilastirma == "F13 vs M2-G")].iloc[0]
    CG = {"M2-G": "#f3a585", "A-G": "#8db8ec"}
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.3, 1.3]})
    ax = axs[0]
    cub = [("M1", T.loc["M1", "bulunan"], T.loc["M1", "yp"], C["M1"], "M1\n2D"), ("M2", T.loc["M2", "bulunan"], T.loc["M2", "yp"], C["M2"], "M2\n3D"),
           ("M8", T.loc["M8", "bulunan"], T.loc["M8", "yp"], C["M8"], "M8\nResEnc-M"), ("M2-G", T.loc["M2K", "bulunan"], T.loc["M2K", "yp"], CG["M2-G"], "M2-G\ngated"),
           ("A-G", ag.bulunan, ag.yp, CG["A-G"], "A-G†\ngated"), ("F13", T.loc["F13", "bulunan"], T.loc["F13", "yp"], C["F13"], "Proposed")]
    x = np.arange(len(cub)); w = 0.36; cols = [c[3] for c in cub]
    b1 = ax.bar(x - w / 2 - 0.01, [c[1] for c in cub], w, color=cols, edgecolor="white", linewidth=1)
    b2 = ax.bar(x + w / 2 + 0.01, [c[2] for c in cub], w, color="white", edgecolor=cols, linewidth=1.2, hatch="////")
    for r in list(b1) + list(b2): ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.3, f"{int(r.get_height())}", ha="center", fontsize=7, color=INK)
    ax.axhline(20, color=INK2, lw=0.6, ls=(0, (3, 2))); ax.text(-0.45, 20.4, "20 GT components", fontsize=6.5, color=INK2)
    ax.text(len(cub) - 0.45, 20.4, "† post hoc", fontsize=6.5, color=INK2, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([c[4] for c in cub], fontsize=6.1); ax.set_ylim(0, 23)
    ax.set_ylabel("Number of components"); ax.set_title("Locked test: detected (solid) vs false-positive (hatched)", fontsize=7.5, loc="left", color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax = axs[1]; rows = []
    kum = ["CV (40)", "CV folds 1–4 (32)", "Locked test (10)"]
    for nm, f in zip(kum, ("nihai/F13_vs_ref_40hasta.csv", "nihai/F13_vs_ref_kat1_4.csv", "kilitli_test/DOGRULAYICI_F13_vs_ref.csv")):
        for _, r in pd.read_csv(os.path.join(S, f)).iterrows(): rows.append((nm, r.karsilastirma.split()[-1], r.dice_fark, r.dice_ga_alt, r.dice_ga_ust, r.p_holm))
    yl, yt = [], []; XT = 0.57
    for i, (nm, ref, d, lo, hi, p) in enumerate(rows):
        y = len(rows) - 1 - i + (2 - kum.index(nm)) * 0.6
        ax.plot([lo, hi], [y, y], color=C[ref], lw=1.6); ax.scatter([d], [y], color=C[ref], marker=MK[ref], s=22, zorder=3, edgecolor="white", linewidth=0.5)
        ps = "<0.001" if p < 0.001 else f"{p:.3f}"; ax.text(XT, y, f"p_Holm {ps}", va="center", fontsize=6.5, color=INK2)
        yl.append(y); yt.append(f"{nm}: vs {ref}")
    y = -1.5                                                       # post hoc satır: ayrı boşluk, içi boş işaretleyici, Holm ailesi dışında
    ax.plot([ph.dice_ga_alt, ph.dice_ga_ust], [y, y], color=C["M2"], lw=1.6)
    ax.scatter([ph.dice_fark], [y], facecolor="white", edgecolor=C["M2"], marker=MK["M2"], s=24, zorder=3, linewidth=1.1)
    ax.text(XT, y, f"p {ph.p_wilcoxon:.3f} (unadjusted)", va="center", fontsize=6.5, color=INK2)
    yl.append(y); yt.append("Locked test (10): vs M2-G (post hoc)")
    ax.axhline(-0.75, color=GRID, lw=0.6, ls=(0, (2, 2)))
    ax.axvline(0, color=INK2, lw=0.7); ax.set_yticks(yl); ax.set_yticklabels(yt, fontsize=6.5); ax.set_xlim(-0.08, 0.86); ax.set_ylim(-2.1, max(yl) + 0.6)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Difference in mean AMF Dice, Proposed − reference (95% bootstrap CI)", fontsize=7.5); ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title("Pre-specified comparisons (filled) and post hoc comparison (open)", fontsize=7.5, loc="right", color=INK)
    fig.tight_layout(); kaydet(fig, "Fig5_locked_test")


if __name__ == "__main__":
    for f in (fig1, fig3, fig4, fig5): f(); print(f.__name__, "tamam")  # Fig. 2: 55_cerceve_sekli.py
