"""
01_hasta_bolme.py: hasta düzeyinde sabit veri bölmesi (deneylerden ÖNCE bir kez çalıştırılır).
- 10 hasta: kilitli test (yalnızca en sonda, nihai modeller sabitlendikten sonra açılır)
- 40 hasta: geliştirme; 5 katlı çapraz doğrulama (her kat 8 hasta)
Tabakalama: AMF tek/iki taraf × AMF hacim üçte biri. FOV'u farklı hastalar ve hasta_028 (artefakt) dağıtılır.
Çıktı: deneyler/bolme/bolme.json, bolme_tablosu.csv, nnU-Net için splits_final.json
"""
import os, json, hashlib
import numpy as np, pandas as pd

BASE = r"C:\Users\user\Desktop\amf_project"
OUT = os.path.join(BASE, "deneyler", "bolme"); os.makedirs(OUT, exist_ok=True)
SEED = 2026
h = pd.read_csv(os.path.join(BASE, "veri_inceleme_v1635", "tablolar", "hasta_duzeyi_ozet.csv"))
h["iki_taraf_amf"] = (h.c1_taraf == "iki_taraf").astype(int)
h["hacim_ucte"] = pd.qcut(h.c1_piksel.rank(method="first"), 3, labels=[0, 1, 2]).astype(int)
h["fov_farkli"] = (h.goruntu_boyutu.astype(str) != h.goruntu_boyutu.astype(str).mode()[0]).astype(int)
h["katman"] = h.iki_taraf_amf.astype(str) + "_" + h.hacim_ucte.astype(str)

def bol(seed):
  rng = np.random.default_rng(seed)
  # Her katmanı karıştır, tüm hastaları katman sırasıyla tek bir listeye diz; sonra 5 parçaya (her biri 10) yılan sırasıyla dağıt.
  order = []
  for k in sorted(h.katman.unique()):
      ids = h.loc[h.katman == k, "hasta"].tolist(); rng.shuffle(ids); order += ids
  bins = [[] for _ in range(5)]
  for i, p in enumerate(order):
      r, c = divmod(i, 5); bins[c if r % 2 == 0 else 4 - c].append(p)
  # Test grubu: rastgele seçilen bir parça (10 hasta). Kalan 40 hasta 5 kata (8'er) yeniden yılan dağıtımıyla bölünür.
  test_bin = int(rng.integers(5)); test = sorted(bins[test_bin])
  dev_order = [p for p in order if p not in test]
  folds = [[] for _ in range(5)]
  for i, p in enumerate(dev_order):
      r, c = divmod(i, 5); folds[c if r % 2 == 0 else 4 - c].append(p)
  folds = [sorted(f) for f in folds]
  return test, folds, order, dev_order

# Denge ölçütü (performanstan bağımsız, önceden tanımlı): her grupta FOV'u farklı hasta <= 2 ve
# her katta iki taraflı AMF hastası >= 1. SEED'den başlayarak bu ölçütü sağlayan ilk tohum kullanılır.
fov = set(h.loc[h.fov_farkli == 1, "hasta"]); bil = set(h.loc[h.iki_taraf_amf == 1, "hasta"])
SEED_KULLANILAN = SEED
while True:
    test, folds, order, dev_order = bol(SEED_KULLANILAN)
    if max(len(fov & set(g)) for g in folds + [test]) <= 2 and min(len(bil & set(g)) for g in folds) >= 1: break
    SEED_KULLANILAN += 1
print("kullanılan tohum:", SEED_KULLANILAN)

h["grup"] = h.hasta.map(lambda p: "test" if p in test else f"kat{[i for i, f in enumerate(folds) if p in f][0]}")
cols = ["hasta", "grup", "iki_taraf_amf", "hacim_ucte", "c1_piksel", "c2_piksel", "fov_farkli", "goruntu_boyutu"]
h[cols].sort_values(["grup", "hasta"]).to_csv(os.path.join(OUT, "bolme_tablosu.csv"), index=False)
print(h.groupby("grup").agg(n=("hasta", "size"), iki_taraf=("iki_taraf_amf", "sum"), amf_medyan=("c1_piksel", "median"),
                            fov_farkli=("fov_farkli", "sum")).to_string())

dev = sorted(dev_order)
splits = [{"train": sorted(set(dev) - set(f)), "val": f} for f in folds]
meta = {"seed_baslangic": SEED, "seed_kullanilan": SEED_KULLANILAN, "denge_olcutu": "her grupta FOV farklı <=2, her katta iki taraflı AMF >=1", "test_kilitli": test, "gelistirme": dev, "katlar": folds,
        "not": "Test hastaları hiçbir eğitim, model seçimi, eşik veya hiperparametre kararında kullanılmaz."}
meta["sha256"] = hashlib.sha256(json.dumps({"t": test, "k": folds}).encode()).hexdigest()
json.dump(meta, open(os.path.join(OUT, "bolme.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(splits, open(os.path.join(OUT, "splits_final.json"), "w"), indent=1)
print("test:", test); print("sha256:", meta["sha256"])
