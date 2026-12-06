"""61_fig1_sema_v2.py: Fig. 1 yeniden çizimi (çizim; hasta verisi yok, ölçeksiz).
(a) Sağ hemimandibulanın lateral şematik görünümü: mandibular kanal, MF ve kanal sistemine aksesuar dallarla bağlanan iki AMF.
(b) Çıkarımda kullanılan MF kapısı: tahmin edilen MF ağırlık merkezi çevresinde yarı genişliği R = 48 voksel olan küp;
küp dışındaki AMF bileşenleri silinir. Çıktı: makale/sekiller/Fig1_problem_schematic.png/.pdf"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse, Rectangle, FancyBboxPatch, PathPatch, FancyArrowPatch
from matplotlib.path import Path
from scipy.interpolate import splprep, splev

KOD = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(os.path.dirname(os.path.dirname(KOD)), "makale", "sekiller")
INK, INK2, BONE, BONE_E, CANAL = "#1d1d1f", "#5a5a60", "#efe9dc", "#8a8172", "#b9ad97"
MF_C, AMF_C, GATE_C, REM_C = "#2a78d6", "#eb6834", "#1b4f9c", "#a3a3a8"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7})


def kapali_egri(pts, n=600, s=0.0):
    p = np.array(pts + [pts[0]], float); tck, _ = splprep([p[:, 0], p[:, 1]], s=s, per=1); x, y = splev(np.linspace(0, 1, n), tck)
    return np.c_[x, y]


def acik_egri(pts, n=200):
    p = np.array(pts, float); tck, _ = splprep([p[:, 0], p[:, 1]], s=0, k=min(3, len(pts) - 1)); x, y = splev(np.linspace(0, 1, n), tck)
    return np.c_[x, y]


def panel_a(ax):
    # mandibula dış hattı (anterior solda)
    out = kapali_egri([(0.55, 2.55), (0.75, 3.45), (1.6, 3.62), (3.5, 3.6), (5.5, 3.55), (6.6, 3.5), (7.15, 3.9), (7.55, 5.35),
                       (7.8, 5.45), (8.05, 4.95), (8.45, 4.85), (8.85, 5.45), (9.25, 5.6), (9.45, 5.2), (9.5, 4.2), (9.45, 2.4),
                       (9.15, 1.25), (8.4, 0.95), (6.0, 0.85), (3.5, 0.75), (1.6, 0.8), (0.85, 1.15), (0.5, 1.8)])
    ax.add_patch(Polygon(out, closed=True, fc=BONE, ec=BONE_E, lw=0.9, zorder=1, joinstyle="round"))
    # dişler: kron alveol kretinin üstünde, kökler kemik içinde (soluk)
    widths = [0.42, 0.42, 0.5, 0.58, 0.58, 0.92, 0.92, 0.88]; x = 0.95; crest = lambda xx: 3.62 - 0.02 * xx
    for i, w in enumerate(widths):
        c = crest(x + w / 2); hgt = 0.62 if i < 3 else (0.5 if i < 5 else 0.46)
        ax.add_patch(FancyBboxPatch((x + 0.03, c - 0.02), w - 0.06, hgt, boxstyle=f"round,pad=0,rounding_size={0.12 if i < 5 else 0.16}",
                                    fc="white", ec=BONE_E, lw=0.7, zorder=3))
        nroot = 2 if i >= 5 else 1; rl = 0.78 if i == 2 else (0.64 if i < 5 else 0.6)
        for k in range(nroot):
            cx = x + w * ((k + 1) / (nroot + 1)); rw = (w - 0.1) / (nroot * 2.2)
            root = Path([(cx - rw, c), (cx - rw * 0.8, c - rl * 0.6), (cx - 0.02, c - rl), (cx + 0.02, c - rl), (cx + rw * 0.8, c - rl * 0.6), (cx + rw, c)],
                        [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3])
            ax.add_patch(PathPatch(root, fc="#f7f3ea", ec="#c9bfae", lw=0.5, zorder=2))
        x += w
    # mandibular kanal (iki duvar + dolgu), mandibular foramenden MF'ye; insizif devam soluk
    MX, MY = 3.05, 2.2
    mid = acik_egri([(8.55, 3.75), (8.0, 2.85), (7.0, 2.05), (5.6, 1.72), (4.3, 1.78), (3.45, 2.02), (MX + 0.18, MY - 0.02)])
    d = np.gradient(mid, axis=0); nrm = np.c_[-d[:, 1], d[:, 0]]; nrm /= np.linalg.norm(nrm, axis=1)[:, None]; hw = np.linspace(0.11, 0.075, len(mid))[:, None]
    up, lo_ = mid + nrm * hw, mid - nrm * hw
    ax.add_patch(Polygon(np.r_[up, lo_[::-1]], closed=True, fc="#e2d8c4", ec="none", zorder=2))
    for w_ in (up, lo_): ax.plot(w_[:, 0], w_[:, 1], color=CANAL, lw=0.8, ls=(0, (3, 1.5)), zorder=2)
    inc = acik_egri([(MX - 0.05, MY - 0.12), (2.3, 1.85), (1.4, 1.75)]); ax.plot(inc[:, 0], inc[:, 1], color=CANAL, lw=0.7, ls=(0, (1, 1.5)), zorder=2)
    ax.text(6.25, 1.48, "mandibular canal", color=INK2, fontsize=6.6, rotation=8, ha="center", va="center", style="italic", zorder=4)
    # MF
    ax.add_patch(Ellipse((MX, MY), 0.46, 0.32, fc="#cfe1f8", ec=MF_C, lw=1.3, zorder=5))
    # AMF: kanal sistemine aksesuar dallarla bağlı
    for (ax_, ay_, r, src) in ((3.78, 1.62, 0.085, (4.05, 1.80)), (3.62, 2.6, 0.065, (3.42, 2.05))):
        br = acik_egri([src, ((src[0] + ax_) / 2 + 0.05, (src[1] + ay_) / 2 - 0.02), (ax_, ay_)], n=60)
        ax.plot(br[:, 0], br[:, 1], color=AMF_C, lw=0.7, ls=(0, (1.5, 1.2)), alpha=0.85, zorder=4)
        ax.add_patch(Ellipse((ax_, ay_), 2 * r, 2 * r * 0.85, fc=AMF_C, ec="#8f3a17", lw=0.6, zorder=6))
    # etiketler (lider çizgili)
    def etiket(xy, xyt, s, col=INK, ha="left"):
        ax.annotate(s, xy, xyt, fontsize=7, color=col, weight="bold", ha=ha, va="center", zorder=7,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.55, shrinkA=1.5, shrinkB=1.5))
    etiket((MX - 0.2, MY - 0.08), (1.25, 1.35), "MF", MF_C, "center")
    etiket((3.85, 1.56), (4.55, 1.05), "AMF", AMF_C)
    etiket((3.69, 2.62), (4.35, 2.62), "AMF", AMF_C)
    ax.text(8.85, 4.3, "ramus", color=INK2, fontsize=6.4, ha="center", style="italic", zorder=4)
    ax.text(5.6, 2.45, "body", color=INK2, fontsize=6.4, ha="center", style="italic", zorder=4)
    ax.annotate("", (0.55, 0.25), (1.85, 0.25), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6, mutation_scale=6))
    ax.text(1.95, 0.25, "anterior", color=INK2, fontsize=6, va="center")
    ax.set_xlim(0.2, 9.8); ax.set_ylim(0.05, 6.0); ax.set_aspect("equal"); ax.axis("off")


def panel_b(ax):
    # MF kapısı: tek hemimandibula içinde (kesit görünümü), voksel birimleri
    R = 48
    ax.add_patch(FancyBboxPatch((-95, -80), 190, 165, boxstyle="round,pad=0,rounding_size=14", fc="#f6f4ef", ec="#c9c4b8", lw=0.7, zorder=0))
    ax.text(-88, 76, "one hemimandible (predicted labels)", fontsize=6.2, color=INK2, va="top")
    ax.add_patch(Rectangle((-R, -R), 2 * R, 2 * R, fc="#eaf1fb", ec=GATE_C, lw=1.0, ls=(0, (3, 2)), zorder=1))
    ax.add_patch(Ellipse((0, 0), 30, 20, fc="#cfe1f8", ec=MF_C, lw=1.2, zorder=3))
    ax.plot([0], [0], marker="+", color=GATE_C, ms=6, mew=1.0, zorder=4)
    ax.text(0, -15, "MF centroid", fontsize=5.8, color=GATE_C, ha="center", va="top", zorder=4)
    # R oku
    ax.add_patch(FancyArrowPatch((0, 0), (R, 0), arrowstyle="<|-|>", mutation_scale=5, lw=0.6, color=GATE_C, zorder=4, shrinkA=0, shrinkB=0))
    ax.text(R / 2 + 4, 4, "R = 48", fontsize=6.0, color=GATE_C, ha="center", va="bottom", zorder=5)
    # adaylar: içeride tutulan, dışarıda silinen
    for x, y, s in ((-24, 26, 7), (22, -30, 9)):
        ax.add_patch(Ellipse((x, y), s, s * 0.85, fc=AMF_C, ec="#8f3a17", lw=0.6, zorder=4))
    for x, y, s in ((-72, 18, 8), (70, 52, 7)):
        ax.add_patch(Ellipse((x, y), s, s * 0.85, fc="white", ec=REM_C, lw=0.8, ls=(0, (2, 1)), zorder=4))
        ax.plot([x - 6, x + 6], [y - 6, y + 6], color=REM_C, lw=0.8, zorder=5); ax.plot([x - 6, x + 6], [y + 6, y - 6], color=REM_C, lw=0.8, zorder=5)
    ax.text(-24, 34, "kept", fontsize=5.8, color=AMF_C, ha="center", va="bottom", weight="bold", zorder=5)
    ax.text(70, 41, "removed", fontsize=5.8, color="#76767b", ha="center", va="top", zorder=5)
    ax.text(0, -R - 6, "MF gate: cube of 96 voxels per side", fontsize=6.2, color=GATE_C, ha="center", va="top", weight="bold", zorder=5)
    ax.set_xlim(-100, 100); ax.set_ylim(-88, 90); ax.set_aspect("equal"); ax.axis("off")


def main():
    fig = plt.figure(figsize=(7.2, 2.75))
    a = fig.add_axes([0.0, 0.0, 0.66, 1.0]); b = fig.add_axes([0.68, 0.06, 0.31, 0.88])
    panel_a(a); panel_b(b)
    fig.text(0.012, 0.95, "a", fontsize=9, weight="bold", color=INK); fig.text(0.675, 0.95, "b", fontsize=9, weight="bold", color=INK)
    for e in ("png", "pdf"): fig.savefig(os.path.join(O, f"Fig1_problem_schematic.{e}"), dpi=400, facecolor="white")
    print("tamam")


if __name__ == "__main__":
    main()
