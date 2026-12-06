"""
11_pilot_veri.py: Pilot (P serisi) için MF merkezli 3B ROI veri kümelerini ve P-son tabanını üretir.
PROTOKOL.md "Pilot" bölümüne uygundur. Yalnızca kat 0.

- ROI: tarafın MF merkezi çevresinde 96×96×96 voksel (yarıçap R=48). R, yalnızca kat 0 EĞİTİM hastalarının
  (kat 1–4, 32 kişi) gerçek etiketlerinde AMF'nin MF merkezine uzaklık dağılımına bakılarak seçildi.
- Eğitim ROI'leri: merkez = gerçek MF merkezi + rastgele ±4 voksel kayma. MF önseli = gerçek MF, rastgele bozulmuş.
- Doğrulama (kat 0) ROI'leri: merkez ve MF önseli = M2'nin (nnU-Net 3B, kat 0) TAHMİN ettiği MF. Gerçek etiket
  yalnızca değerlendirme için kesilir.
- Dataset503_AMFROI   : 1 kanal (görüntü)                -> P0
- Dataset504_AMFROIMF : 2 kanal (görüntü + MF önseli)    -> P1
  Etiketler iki veri kümesinde aynı: 0 arka plan, 1 AMF, 2 MF.
- P-son: M2 çıktısında, tahmin edilen MF merkezli ROI kutularının dışında kalan AMF vokselleri silinir.
"""
import os, json
import numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi

BASE = r"C:\Users\user\Desktop\amf_project\deneyler"
RAW = r"D:\amf_deneyler\nnUNet_raw"; PRE = r"D:\amf_deneyler\nnUNet_preprocessed"
M2 = r"D:\amf_deneyler\nnUNet_results\Dataset501_AMF\AMF_nnUNet__nnUNetPlans__3d_fullres\fold_0\validation"
PIL = r"D:\amf_deneyler\pilot"
R = 48
rng = np.random.default_rng(2026)
B = json.load(open(os.path.join(BASE, "bolme", "bolme.json"), encoding="utf-8"))
TR = sorted(p for k in (1, 2, 3, 4) for p in B["katlar"][k]); VAL = sorted(B["katlar"][0])
D3, D4 = os.path.join(RAW, "Dataset503_AMFROI"), os.path.join(RAW, "Dataset504_AMFROIMF")


def rd(f): return sitk.GetArrayFromImage(sitk.ReadImage(f))


def wr(a, f):
    im = sitk.GetImageFromArray(a); im.SetSpacing((1.0, 1.0, 1.0)); sitk.WriteImage(im, f, useCompression=True)


def sides(n):
    m = n // 2; return (("A", 0, m), ("B", m, n))


def crop(a, c):
    """c: merkez (z,y,x). Taşan kısım 0 ile doldurulur. Döner: kesit, (başlangıç) koordinatları."""
    out = np.zeros((2 * R,) * 3, a.dtype); lo = [int(round(ci)) - R for ci in c]
    src = tuple(slice(max(l, 0), min(l + 2 * R, s)) for l, s in zip(lo, a.shape))
    dst = tuple(slice(s.start - l, s.stop - l) for s, l in zip(src, lo))
    out[dst] = a[src]; return out, lo


def perturb(m):
    """Tahmin hatasını taklit et: genişlet/daralt (0–2 voksel) ve ±3 voksel kaydır."""
    k = int(rng.integers(-1, 3))
    if k > 0: m = ndi.binary_dilation(m, iterations=k)
    elif k < 0: m = ndi.binary_erosion(m, iterations=-k) if ndi.binary_erosion(m, iterations=-k).any() else m
    sh = rng.integers(-3, 4, size=3); m = np.roll(m, tuple(int(s) for s in sh), axis=(0, 1, 2))
    return m


def main():
    for D in (D3, D4):
        for s in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"): os.makedirs(os.path.join(D, s), exist_ok=True)
    os.makedirs(os.path.join(PIL, "Pson"), exist_ok=True)
    meta, kapsam = {}, []
    # --- eğitim ROI'leri
    for p in TR:
        img = rd(os.path.join(RAW, "Dataset501_AMF", "imagesTr", f"{p}_0000.nii.gz"))
        lab = rd(os.path.join(RAW, "Dataset501_AMF", "labelsTr", f"{p}.nii.gz"))
        for t, a, b in sides(img.shape[0]):
            mf = np.zeros(lab.shape, bool); mf[a:b] = lab[a:b] == 2
            if not mf.any(): continue
            c = np.argwhere(mf).mean(0) + rng.integers(-4, 5, size=3)
            ci, lo = crop(img, c); cl, _ = crop(lab, c)
            # kapsam: bu taraftaki AMF'nin ROI içinde kalan oranı (yalnızca eğitim hastaları; R seçimi için)
            amf_side = np.zeros(lab.shape, bool); amf_side[a:b] = lab[a:b] == 1
            if amf_side.any(): kapsam.append((p, t, int((cl == 1).sum()), int(amf_side.sum())))
            prior = perturb(crop(mf.astype(np.uint8), c)[0].astype(bool)).astype(np.uint8)
            cid = f"{p}_{t}"
            wr(ci, os.path.join(D3, "imagesTr", f"{cid}_0000.nii.gz")); wr(ci, os.path.join(D4, "imagesTr", f"{cid}_0000.nii.gz"))
            wr(prior, os.path.join(D4, "imagesTr", f"{cid}_0001.nii.gz"))
            for D in (D3, D4): wr(cl.astype(np.uint8), os.path.join(D, "labelsTr", f"{cid}.nii.gz"))
            meta[cid] = {"hasta": p, "taraf": t, "lo": lo, "kume": "egitim"}
    # --- doğrulama ROI'leri (M2 tahmini MF) ve P-son
    for p in VAL:
        img = rd(os.path.join(RAW, "Dataset501_AMF", "imagesTr", f"{p}_0000.nii.gz"))
        lab = rd(os.path.join(RAW, "Dataset501_AMF", "labelsTr", f"{p}.nii.gz"))
        pim = sitk.ReadImage(os.path.join(M2, f"{p}.nii.gz")); pred = sitk.GetArrayFromImage(pim)
        keep = np.zeros(pred.shape, bool)
        for t, a, b in sides(img.shape[0]):
            mf = np.zeros(pred.shape, bool); mf[a:b] = pred[a:b] == 2
            if not mf.any(): meta[f"{p}_{t}"] = {"hasta": p, "taraf": t, "lo": None, "kume": "dogrulama", "not": "M2 MF yok"}; continue
            c = np.argwhere(mf).mean(0)
            ci, lo = crop(img, c); cl, _ = crop(lab, c); prior = crop(mf.astype(np.uint8), c)[0]
            cid = f"{p}_{t}"
            wr(ci, os.path.join(D3, "imagesTs", f"{cid}_0000.nii.gz")); wr(ci, os.path.join(D4, "imagesTs", f"{cid}_0000.nii.gz"))
            wr(prior, os.path.join(D4, "imagesTs", f"{cid}_0001.nii.gz"))
            for D in (D3, D4): wr(cl.astype(np.uint8), os.path.join(D, "labelsTs", f"{cid}.nii.gz"))
            meta[cid] = {"hasta": p, "taraf": t, "lo": lo, "kume": "dogrulama"}
            box = tuple(slice(max(l, 0), min(l + 2 * R, s)) for l, s in zip(lo, pred.shape)); keep[box] = True
        ps = pred.copy(); ps[(ps == 1) & ~keep] = 0
        o = sitk.GetImageFromArray(ps.astype(np.uint8)); o.CopyInformation(pim); sitk.WriteImage(o, os.path.join(PIL, "Pson", f"{p}.nii.gz"), useCompression=True)
    ntr = sum(1 for v in meta.values() if v["kume"] == "egitim")
    lab = {"background": 0, "amf": 1, "mental_foramen": 2}
    json.dump({"channel_names": {"0": "CBCT"}, "labels": lab, "numTraining": ntr, "file_ending": ".nii.gz",
               "description": "Pilot P0: MF merkezli 96^3 ROI, görüntü"}, open(os.path.join(D3, "dataset.json"), "w"), indent=1)
    json.dump({"channel_names": {"0": "CBCT", "1": "noNorm"}, "labels": lab, "numTraining": ntr, "file_ending": ".nii.gz",
               "description": "Pilot P1: MF merkezli 96^3 ROI, görüntü + MF önseli (eğitimde bozulmuş gerçek MF, çıkarımda M2 tahmini)"},
              open(os.path.join(D4, "dataset.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(PIL, "roi_meta.json"), "w"), indent=1)
    k = np.array([[a, b] for _, _, a, b in kapsam]);
    print(f"eğitim ROI: {ntr}; AMF'li eğitim tarafı: {len(kapsam)}; ROI içindeki AMF voksel oranı: {k[:,0].sum()/k[:,1].sum():.3f}; "
          f"AMF'si tamamen içeride taraf: {(k[:,0]==k[:,1]).sum()}/{len(k)}; tamamen dışarıda: {(k[:,0]==0).sum()}")
    print("doğrulama ROI:", sum(1 for v in meta.values() if v["kume"] == "dogrulama" and v["lo"]), "| M2 MF olmayan taraf:",
          [k_ for k_, v in meta.items() if v.get("not")])


if __name__ == "__main__":
    main()
