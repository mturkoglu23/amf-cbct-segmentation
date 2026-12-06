"""47_makale_tablolari.py: Makale tabloları (salt okuma; sonuç CSV'lerinden). Çıktı: sonuclar/makale/tablolar.md"""
import os, pandas as pd
S = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sonuclar"); O = os.path.join(S, "makale")
AD = {"M1": "M1 (nnU-Net 2D)", "M2": "M2 (nnU-Net 3D)", "M8": "M8 (nnU-Net ResEnc-M)", "M1K": "M1-G", "M2K": "M2-G", "M8K": "M8-G",
      "F4K": "A-G", "F8": "Fusion-G", "F13F": "Fusion-G", "F13U": "Consensus", "F13": "F13 (proposed)", "F14F": "F14 fusion-G", "F14": "F14"}
def taraf_cv(m):
    f = lambda k: "F13UR_kat0_taraf.csv" if (m == "F13U" and k == 0) else f"{m}_kat{k}_taraf.csv"
    return pd.concat([pd.read_csv(os.path.join(S, f(k))) for k in range(5)])
def taraf_kt(m): return pd.read_csv(os.path.join(S, f"KT_{m}_taraf.csv"))
def satir(r, t):
    p, n = t[t.gt_amf], t[~t.gt_amf]
    hd = "–" if pd.isna(r.amf_hd95_medyan) else f"{r.amf_hd95_medyan:.1f}"
    return (f"{r.amf_dice:.3f} ± {r.amf_dice_sd:.3f} | {r.amf_nsd:.3f} | {hd} | {int(r.bulunan)}/{int(r['gt'])} ({100*r.duyarlilik:.1f}) | "
            f"{int(r.yp)} ({r.yp_hasta:.2f}) | {r.bilesen_f1:.3f} | {int(p.pred_amf.sum())}/{len(p)} | {int((~n.pred_amf).sum())}/{len(n)} | {r.mf_dice:.3f}")
H = "| Method | AMF Dice | AMF NSD | AMF HD95 (median, vox) | Detected/GT (sens., %) | FP (per patient) | Component F1 | Side sens. | Side spec. | MF Dice |\n|---|---|---|---|---|---|---|---|---|---|"
L = []
for baslik, f, mods, tf in (("Table 2. Five-fold cross-validation, 40 development patients (75 GT AMF components; 48 AMF-positive and 32 AMF-negative hemimandibles).", "nihai/ozet_40hasta.csv", ["M1", "M2", "M8", "M1K", "M2K", "M8K", "F13", "F14"], taraf_cv),
                            ("Table 4a. Ablation, five-fold cross-validation (40 patients).", "nihai/ozet_40hasta.csv", ["F4K", "F8", "F13U", "F13"], taraf_cv),
                            ("Table 6a. Locked test set, 10 patients (20 GT AMF components; 12 AMF-positive and 8 AMF-negative hemimandibles).", "kilitli_test/ozet.csv", ["M1", "M2", "M8", "M1K", "M2K", "M8K", "F13", "F14"], taraf_kt),
                            ("Table 6b. Ablation, locked test set (10 patients).", "kilitli_test/ozet.csv", ["F13F", "F13U", "F13"], taraf_kt)):
    T = pd.read_csv(os.path.join(S, f), index_col=0); L += [f"\n**{baslik}**\n", H]
    for m in mods: L.append(f"| {AD[m]} | " + satir(T.loc[m], tf(m)) + " |")
def pf(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
L += ["\n**Table 3. Pre-registered comparison of F13 with the reference methods (paired per-patient Wilcoxon on AMF Dice, Holm-adjusted; 95% CI from patient-level bootstrap).**\n",
      "| Evaluation set | Comparison | ΔDice [95% CI] | ΔComponent F1 [95% CI] | Better/worse patients | p | p (Holm) |\n|---|---|---|---|---|---|---|"]
for nm, f in (("CV, 40 patients", "nihai/F13_vs_ref_40hasta.csv"), ("CV folds 1–4, 32 patients", "nihai/F13_vs_ref_kat1_4.csv"), ("Locked test, 10 patients", "kilitli_test/DOGRULAYICI_F13_vs_ref.csv")):
    for _, r in pd.read_csv(os.path.join(S, f)).iterrows():
        L.append(f"| {nm} | F13 vs {r.karsilastirma.split()[-1]} | {r.dice_fark:+.3f} [{r.dice_ga_alt:.3f}; {r.dice_ga_ust:.3f}] | {r.f1_fark:+.3f} [{r.f1_ga_alt:.3f}; {r.f1_ga_ust:.3f}] | {r.iyi}/{r.kotu} | {pf(r.p_wilcoxon)} | {pf(r.p_holm)} |")
L += ["\n**Table 4b. Ablation and secondary comparisons (exploratory; Holm within family).**\n",
      "| Evaluation set | Comparison | ΔDice [95% CI] | ΔComponent F1 [95% CI] | Better/worse | p | p (Holm) |\n|---|---|---|---|---|---|---|"]
for nm, f in (("CV, 40", "nihai/F13_ablasyon_40hasta.csv"), ("CV folds 1–4", "nihai/F13_ablasyon_kat1_4.csv"), ("Locked test", "kilitli_test/ikincil_F13_ablasyon.csv"),
              ("CV, 40", "nihai/F14_vs_F13_40hasta.csv"), ("Locked test", "kilitli_test/ikincil_F14_vs_F13.csv"),
              ("CV, 40", "nihai/F14_vs_ref_40hasta.csv"), ("Locked test", "kilitli_test/ikincil_F14_vs_ref.csv")):
    for _, r in pd.read_csv(os.path.join(S, f)).iterrows():
        a, b = r.karsilastirma.split(" vs ")
        L.append(f"| {nm} | {AD.get(a, a)} vs {AD.get(b, b)} | {r.dice_fark:+.3f} [{r.dice_ga_alt:.3f}; {r.dice_ga_ust:.3f}] | {r.f1_fark:+.3f} [{r.f1_ga_alt:.3f}; {r.f1_ga_ust:.3f}] | {r.iyi}/{r.kotu} | {pf(r.p_wilcoxon)} | {pf(r.p_holm)} |")
E = pd.read_csv(os.path.join(O, "egitim_kararliligi.csv"))
L += ["\n**Table 5. AMF learning collapse across all completed training runs (final 25 epochs, mean AMF pseudo-Dice < 0.01).**\n",
      "| Network | MIL term | Outer-fold runs collapsed | Inner-split runs collapsed | Total |\n|---|---|---|---|---|"]
for m in ["M1", "M2", "M8", "Network B (F1)", "Network A (F4)", "F5"]:
    d = E[E.model == m]; o, i = d[d.rol == "outer"], d[d.rol == "inner"]
    L.append(f"| {m} | {'yes' if d.mil.iloc[0] else 'no'} | {int(o.cokme.sum())}/{len(o)} | " + (f"{int(i.cokme.sum())}/{len(i)}" if len(i) else "–") + f" | {int(d.cokme.sum())}/{len(d)} |")
K = pd.read_csv(os.path.join(S, "nihai", "kat_bazinda.csv")); K.columns = ["m", "k"] + list(K.columns[2:])
L += ["\n**Table S4. Per-fold results (AMF Dice / detected/GT / FP / component F1).**\n", "| Method | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |\n|---|---|---|---|---|---|"]
for m in ["M1", "M2", "M8", "F4K", "F8", "F13U", "F13", "F14"]:
    L.append(f"| {AD[m]} | " + " | ".join(f"{r.amf_dice:.3f} / {int(r.bulunan)}/{int(r['gt'])} / {int(r.yp)} / {r.bilesen_f1:.3f}" for _, r in K[K.m == m].sort_values("k").iterrows()) + " |")
open(os.path.join(O, "tablolar.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
