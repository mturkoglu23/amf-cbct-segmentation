# Deney protokolü: AMF / MF segmentasyonu (v1635)

**Sabitlenme tarihi:** 13 Kasım 2026. Bu belge, ilk eğitim başlamadan önce yazıldı.

Sonradan yapılacak değişiklikler alttaki "Değişiklik kaydı" bölümüne tarih ve gerekçeyle eklenir. Hiçbir karar test sonucuna bakılarak verilmez.

## 1. Veri
- **Kaynak:** `yeni_patient_based/aksesuar_mf_v1635-.../train`.
  - 50 hasta; etiketleri uzmanlar onayladı (13.11.2026).
  - `__MACOSX` ve `._*` dosyaları dışlanır.
- **Sınıflar:** 0 arka plan, 1 AMF, 2 MF.
- **Bağımsız birim:** hasta. Kesitler bağımsız örnek sayılmaz.
- **Hacim:** Her hasta için sagittal kesitler eksen 0 boyunca yığılır; dizi (N, H, W) ≈ 667³ ve 8 bittir. Kaynak: `kod/02_nnunet_veri_hazirla.py`.
- **Voksel aralığı:** Bilinmiyor. (1, 1, 1) izotropik varsayılır. Mesafe ölçütleri voksel cinsinden raporlanır. Cihazın voksel boyutu öğrenilirse mm'ye yalnızca ölçekle çevrilir; eğitim değişmez.
- **Yoğunluk:** HU değil, 8 bit gri düzey. Her hacim kendi içinde z-skor ile normalleştirilir (nnU-Net'in BT dışı varsayılanı).

## 2. Veri bölme (sızıntı önlemi)
- **Kilitli test:** 10 hasta.
- **Geliştirme:** 40 hasta; hasta bazlı 5 katlı çapraz doğrulama, her katta 8 hasta.
- **Kayıtlar:** `bolme/bolme.json` (SHA-256 `5d8130ab…`), `bolme/bolme_tablosu.csv`, `bolme/splits_final.json`.
- **Tabakalama:** AMF tek/iki taraf × AMF hacim üçte biri. Bölme önceden tanımlı bir denge ölçütüyle seçildi; performanstan bağımsızdır:
  - her grupta farklı FOV'lu hasta ≤ 2,
  - her katta iki taraflı AMF ≥ 1.
  - Ölçütü sağlayan ilk tohum kullanıldı: 2031.
- Test hastaları nnU-Net planlamasına (yoğunluk istatistikleri, yama boyutu) **girmez**; `imagesTs` klasöründe tutulur.
- Bütün model seçimi, hiperparametre, eşik ve son işleme kararları **yalnızca 40 geliştirme hastasının kat-dışı (out-of-fold) doğrulama tahminleriyle** verilir.
- Test kümesi yalnızca en sonda, nihai modeller sabitlendikten sonra **bir kez** açılır.

## 3. Karşılaştırılan temel yöntemler
Bütün yöntemler **aynı nnU-Net v2 iş akışında** eğitilir. Böylece şunlar bütün yöntemlerde aynıdır:
- veri yükleme ve ön işleme,
- yama örnekleme (ön plan aşırı örneklemesi %33),
- veri artırma (nnU-Net varsayılanı),
- kayıp (Dice + çapraz entropi),
- eğitim bütçesi,
- çıkarım (kayan pencere ve ayna TTA),
- değerlendirme kodu.

Yöntemler yalnızca **ağ mimarisinde** ve özgün yazarlarının önerdiği **optimizasyon ayarında** ayrışır.

| Kod | Yöntem | Girdi | Ağ | Optimizasyon |
|---|---|---|---|---|
| M1 | nnU-Net 2B | 1 sagittal kesit | nnU-Net planındaki U-Net (derin denetimli) | SGD, Nesterov, lr 0,01, poly |
| M2 | nnU-Net 3B tam çözünürlük | 3B yama | nnU-Net planındaki U-Net (derin denetimli) | SGD, Nesterov, lr 0,01, poly |
| M3 | Önceden eğitilmiş kodlayıcılı 2B U-Net | 1 sagittal kesit | U-Net + ResNet-34 kodlayıcı (ImageNet ağırlıkları, segmentation-models-pytorch) | AdamW, lr 3e-4, wd 1e-4, poly |
| M4 | 2.5B U-Net | 5 komşu sagittal kesit (z−2…z+2) kanal olarak | M3 ile aynı ağ; ilk katman 5 kanala uyarlandı | M3 ile aynı |
| M5 | 3B MedNeXt | 3B yama | MedNeXt-S k3 (MONAI uygulaması; init_filters 32) | AdamW, lr 1e-3, wd 1e-5, poly |
| M6 | 3B SwinUNETR | 3B yama | SwinUNETR (MONAI, feature_size 48, sıfırdan, gradient checkpointing) | AdamW, lr 1e-4, wd 1e-5, poly |

- M3 ile M4 aynı ağı kullanır. Fark yalnızca komşu kesit bağlamıdır; böylece 2.5B bağlamın etkisi ayrıca ölçülür.
- M5 ve M6 derin denetimsiz eğitilir; özgün çıktı yapıları tek çıkışlıdır.
- M5 ve M6'nın yama boyutu, nnU-Net 3B planındaki yama boyutudur. 32'ye bölünme gereği varsa en yakın uygun boyut kullanılır ve kaydedilir.

## 4. Eğitim bütçesi
- **Bütün yöntemler:** 250 epok × 250 iterasyon, eşit bütçe (nnU-Net `250epochs` varyantı).
- **Gerekçe:** 30 eğitim (6 yöntem × 5 kat) tek GPU'da yapılacak; 1000 epok her 3B eğitimi yaklaşık bir güne çıkarır.
- **Duyarlılık kontrolü:** M2, bir katta 1000 epokla ayrıca eğitilip 250 epokla karşılaştırılacak. Amaç, bütçenin sıralamayı değiştirmediğini göstermek.
- **Checkpoint:** Son epok kullanılır (nnU-Net varsayılanı). Doğrulama skoruna göre "en iyi epok" seçilmez; bu, doğrulamaya aşırı uyumu önler.
- **Tohum:** Temel karşılaştırmada her kat tek eğitimdir; tohum 0. Finalist modeller daha sonra 3 tohumla tekrarlanacak.
- **Donanım:** RTX 4090 24 GB, i9-14900K, 128 GB RAM, karma hassasiyet (AMP). Eğitim süresi, parametre sayısı ve çıkarım süresi kaydedilir.

## 5. Değerlendirme (önceden tanımlı)
Bütün ölçütler, 40 geliştirme hastasının kat-dışı tahminlerinden **hasta başına 3B** olarak hesaplanır. Ardından hastalar üzerinden özetlenir.
- **Ana ölçüt:** AMF 3B Dice (hasta başına, sonra ortalama).
- **İkincil ölçütler:**
  - MF 3B Dice
  - AMF ve MF için NSD (yüzey Dice; tolerans 2 voksel)
  - HD95 (voksel). Tahmin boşsa HD95 tanımsızdır; ayrıca raporlanır ve hesaba katılmaz.
- **Nesne düzeyi (AMF):**
  - AMF bileşen duyarlılığı: 3B bağlantılı bileşen, en az bir tahmin vokseliyle örtüşürse bulunmuş sayılır.
  - Hasta başına yanlış pozitif bileşen sayısı.
- **Taraf düzeyi (AMF var / yok):**
  - Hacim, sagittal eksenin ortasından iki çene yarısına ayrılır (100 taraf; 60 tarafta AMF var).
  - Tarafta en az bir AMF tahmin bileşeni varsa "var" denir.
  - Duyarlılık ve özgüllük hesaplanır. Taraf ayrımı yalnızca değerlendirme içindir.
- **Boş tahmin:** Dice = 0, NSD = 0 sayılır.
- **Son işleme:** Yok; ham argmax. Bütün yöntemlerde aynıdır.
- **Belirsizlik:** Hasta düzeyinde bootstrap ile %95 güven aralığı (10.000 yeniden örnekleme).
- **Yöntem karşılaştırması:** Hasta başına eşleşmiş Wilcoxon işaretli sıralar testi, Holm düzeltmesi. Kat skorları bağımsız tekrar sayılmaz.

## 6. Sınırlılıklar (makalede açıkça belirtilecek)
- Tek merkez; dış doğrulama verisi yok.
- AMF'siz hasta yok. Özgüllük yalnızca taraf düzeyinde ölçülebiliyor.
- Voksel aralığı bilinmiyor.
- 8 bit JPEG kaynaklı kayıplı sıkıştırma.

## Değişiklik kaydı
Bütün değişiklikler 13.11.2026'da, **ilk eğitimden önce** yapıldı. Hiçbiri sonuçlara bakılarak yapılmadı; gerekçe yalnızca bellek ve süre ölçümleridir.

- **nnU-Net planı:** 2B yama 384×704 (batch 12), 3B yama 160×96×160 (batch 2). M3–M6 aynı yamaları kullanır; bütün boyutlar 32'ye bölünüyor.
- **M5 MedNeXt:**
  - Çekirdek boyutu 3 (MedNeXt-S k3, yazarların temel ayarı); init_filters 32.
  - Batch 2 tek seferde belleği aştı (yaklaşık 20,5 GB; Windows'ta paylaşılan belleğe taşıp 5,9 sn/iterasyon). Bu yüzden iki yarım batch ile **gradyan biriktirme** yapılır; etkin batch 2 korunur.
  - Sonuç: batch Dice her yarım batch için ayrı hesaplanır (küçük fark).
- **M6 SwinUNETR:** Ortak yama boyutunda belleğe sığması için gradient checkpointing kullanılır. Bu yalnızca belleği azaltır, sonucu değiştirmez (12,9 GB; 0,59 sn/iterasyon).
- **torch.compile:** Windows'ta Triton bulunmadığından bütün yöntemlerde kapalı.
- **Çalıştırma düzeni:** Bütün eğitimler tek GPU'da **sıralı** çalıştırılır. Sıra kat önceliklidir: kat 0'da M2, M1, M3, M4, M5, M6, ardından kat 1–4.
  - İki işin aynı anda çalıştırılması denendi ve verimsiz bulundu: 3B epok süresi 52 sn'den 150 sn'ye çıktı.
  - Paralel denemede başlayan M1 kat 0 eğitimi (3 epok) silinip baştan başlatılacak. Bu eğitimden hiçbir sonuç kullanılmadı.
- **13.11.2026, 20:15: Kapsam daraltma (kullanıcı kararı).**
  - Temel yöntem karşılaştırması yalnızca **kat 0** üzerinde yapılır: 32 eğitim, 8 doğrulama hastası. Kat 1–4 eğitimleri iptal edildi.
  - Karar, ilk dört yöntemin kat 0 sonuçları görüldükten sonra, hesaplama süresini azaltmak için verildi. Henüz bitmemiş M5 ve M6 sonuçlarına bakılmadan alındı.
  - **Sonuç:** Kat 0 karşılaştırması *keşif amaçlıdır* (n = 8 hasta) ve yön belirlemek için kullanılır. İstatistiksel üstünlük iddiası bu sonuçlarla kurulmaz.
  - **Makale için ön koşul:** Nihai tabloda en azından seçilen temel yöntem(ler) ve önerilen model **aynı 5 katla** değerlendirilmelidir. Model geliştirme kararları kat 0'a dayandığı için, nihai kanıt kat 1–4 ve kilitli test kümesinden gelir.
- **14.11.2026, 10:05: M5 MedNeXt ilk koşusu geçersiz (uygulama hatası).**
  - **Sorun:** Gradyan biriktirme için batch ikiye bölündü; nnU-Net'in batch Dice'ı her yarıda ayrı hesaplandı. Etiketsiz yamalarda boş tahmin kayıpta ödül aldı.
  - **Sonuç:** Model epok 6'dan sonra her yeri arka plan olarak tahmin etmeye başladı. Doğrulama Dice'ı 0 oldu; epok 97'den sonra kayıp NaN'a gitti.
  - **Düzeltme:**
    - Batch bölünmüyor (batch 2, tek geçiş).
    - Belleğe sığdırmak için her MedNeXt bloğunda gradient checkpointing kullanılıyor.
    - Bütün hiperparametreler aynı kaldı: lr, wd, epok, yama.
  - Hatalı koşu `D:\amf_deneyler\arsiv_hatali\` altına arşivlendi ve hiçbir sonucu kullanılmıyor. Bu, bir hiperparametre araması değil, hata düzeltmesidir.
- **14.11.2026, 17:00: Elektrik kesintisi.**
  - Düzeltilmiş M5 koşusu epok 42'de kesildi. Ara kayıt (50 epokta bir) henüz oluşmamıştı; yalnızca doğrulamaya göre seçilmiş "en iyi" kayıt vardı.
  - Bu kayıttan devam etmek checkpoint seçim kuralını (son epok) zedeleyeceği için M5 kat 0 **baştan** başlatıldı. Ayarlar aynı.
  - Kesintiden önceki 42 epokta kayıp normal azalıyordu ve ara doğrulama Dice'ı sıfırdan büyüktü; düzeltmenin işe yaradığı görüldü.
- **14.11.2026, 18:05: Ek analiz E1, "yalnızca etiketli kesitlerle eğitim" (kullanıcı isteği).**
  - **Soru:** Eğitimde boş kesitleri dışlamak sonuçları nasıl etkiler?
  - **Tasarım:** M3 ile aynı ağ (ResNet34 U-Net 2B), aynı ayarlar ve aynı bütçe. Tek fark: ön plan aşırı örneklemesi %100. Her eğitim örneği AMF veya MF içeren bir kesitten alınır; M3'te bu oran %33.
  - **Değerlendirme:** Diğer yöntemlerle aynı. Kat 0'ın 8 hastasında, **hacmin tamamında**.
  - **Beklenti (önceden yazıldı):** Yanlış pozitif sayısı artar, taraf özgüllüğü düşer; AMF Dice belirgin değişmeyebilir.
  - **Önemli:** Değerlendirmenin yalnızca etiketli kesitlerde yapılması, gerçek etiket bilgisini kullandığı için ana sonuç olarak **kabul edilmez**. Gerekirse yalnızca ek bilgi olarak verilir.
- **14.11.2026, 20:35: E1 sonucu (kat 0, 8 hasta, hacmin tamamı).**
  - Yalnızca etiketli kesitlerle eğitim (E1), M3'e göre kötüleşti:
    - AMF Dice 0,219 → 0,174; MF Dice 0,709 → 0,609.
    - Hasta başına yanlış AMF parçası 2,12 → 17,38.
    - Taraf özgüllüğü 4/7 → 0/7; MF HD95 medyanı 2,8 → 327 voksel.
  - Önceden yazılan beklenti doğrulandı. Ham sonuçlar: `sonuclar/M3E_kat0_*.csv`.

## Pilot: MF'ye dayalı iki aşamalı AMF segmentasyonu (P serisi)
**Yazılma tarihi:** 14.11.2026, MedNeXt kat 0 sonucu görülmeden önce.

**Hipotez:** AMF'yi tahmin edilen MF'nin çevresindeki 3B bölgede (ROI) tam çözünürlükte aramak ve modele MF konum önselini vermek iki şey sağlar:
- Uzak yanlış pozitifleri azaltır.
- AMF bulma oranını, güçlü referans M2'ye (nnU-Net 3B) göre artırır.

**Değerlendirme:** Kat 0 (8 hasta), hacmin tamamında, `kod/05_degerlendir.py` ile.
- Odak ölçütler: hasta başına yanlış AMF parçası, AMF parçası bulma oranı ve taraf özgüllüğü.
- Ardından AMF Dice, NSD ve MF ölçütleri.

**Kollar (eşit bütçe: 250 epok × 250 iterasyon, nnU-Net 3B akışı):**

| Kod | Açıklama | Eğitim gerektirir mi? |
|---|---|---|
| P-son | M2 çıktısı + anatomik son işleme: tahmin edilen MF'ye uzaklığı sınırı aşan AMF parçaları silinir | Hayır |
| P0 | ROI içinde yalnızca görüntü; AMF segmentasyonu | Evet |
| P1 | ROI içinde görüntü + MF önseli kanalı (maske) | Evet |
| P2 | P1 + örnek duyarlı kayıp | Evet. Ancak P0 ve P1 sonuçlarına göre karar verilir; bu kararın kaydı tutulur |

**Akış:**
- **1. aşama:** MF, M2'nin (nnU-Net 3B, kat 0) tahminlerinden alınır. M2 yeniden eğitilmez.
- **ROI:** Her taraftaki tahmin edilmiş MF'nin merkezi çevresinde sabit boyutlu 3B kesit. Boyut, **yalnızca kat 0 eğitim hastalarının (32 kişi)** gerçek etiketlerinde AMF'nin MF merkezine en büyük uzaklığına pay eklenerek seçilir. Doğrulama hastaları bu seçimde kullanılmaz.
- **Son çıktı:** MF M2'den, AMF 2. aşamadan alınır. ROI dışında AMF tahmini yoktur.
- **Eğitimde MF önseli:** Eğitim hastalarında MF önseli **gerçek MF etiketinden** üretilir ve tahmin hatasını taklit etmek için rastgele bozulur: 0–2 voksel genişletme/daraltma ve ±3 voksel kaydırma.
  - Kat-dışı 1. aşama tahminleri bu pilotta kullanılmıyor; 4 ek eğitim gerektirirdi.
  - Çıkarımda **yalnızca tahmin edilen MF** kullanılır, dolayısıyla test bilgisi sızmaz.
  - Eğitim ile çıkarım arasındaki önsel farkı bir sınırlılık olarak kaydedilir.
- **Ret ölçütü:** P0 ve P1, M2'ye ve P-son'a göre hasta başına yanlış pozitif sayısında ve bulma oranında iyileşme göstermezse hipotez bu biçimiyle reddedilir.
- **Kapsam:** Kat 0'da yalnızca 8 hasta var; bu nedenle sonuçlar keşif amaçlıdır.
- **14.11.2026, 21:10: Pilot hazırlığı tamamlandı.**
  - **ROI:** 96³ (R = 48). Kat 0 eğitim hastalarında AMF vokselllerinin %99,6'sı ROI içinde; 39 AMF'li taraftan 38'inde AMF tamamen içeride.
  - **Doğrulama tarafları:** M2, kat 0 doğrulama hastalarının 16 tarafının hepsinde MF buldu; 16 ROI oluşturuldu.
  - **P-son sonucu (M2'ye göre):**
    - AMF Dice 0,289 → 0,292.
    - Hasta başına yanlış AMF parçası 1,25 → 0,38.
    - Taraf özgüllüğü 5/7 → 6/7.
    - Bulunan AMF parçası 9/16 → 8/16; taraf duyarlılığı 8/9 → 7/9.
  - **Değerlendirme:** P-son, eğitim gerektirmeyen güçlü bir taban. P0 ve P1'in özellikle **bulma oranında** P-son'u geçmesi gerekiyor.
  - **nnU-Net planı (P0/P1):** yama 96³, batch 3.
  - **İç kontrol kümesi:** nnU-Net'in iç doğrulama kümesi, eğitim ROI'lerinden ilk 4'ü (eğitimle örtüşüyor). Bu küme yalnızca nnU-Net'in iç kontrolü için; resmi değerlendirme `kod/12_pilot_cikarim.py` ile yapılır.

### 2026-11-14 22:55 — M5 (MedNeXt) ikinci kez ıraksadı
- **Gözlem:** Kaldığı yerden sürdürülen M5 kat 0 eğitimi epok 73'te `train_loss nan` verdi. Epok 73–120 arasında kayıp NaN, pseudo Dice 0 kaldı. Iraksamadan önce (epok 72) eğitim normal seyrediyordu (train_loss −0,57).
- **Karar:** Son epok kuralı geçerli olduğundan bu koşu kullanılamaz. Eğitim durduruldu; kat 0 klasörü `D:\amf_deneyler\arsiv_hatali\M5_fold0_NaN_epok73_20261114` altına taşındı. M5 için resmî sonuç **belirlenemedi**.
- **Pilot:** P0 ve P1 eğitimi hemen başlatıldı (bekleme ortadan kalktı).
- **Açık konu:** MedNeXt'in yeniden denenmesi (ör. daha düşük öğrenme oranı ve/veya fp32/bf16) kullanıcı kararına bırakıldı. Herhangi bir düzeltme, yöntemler arası adalet için gerekçesiyle buraya yazılacak; başarısız koşular makalede raporlanacak.
- **Kullanıcı kararı (2026-11-14):** MedNeXt yeniden denenmeyecek. Makalede "iki bağımsız denemede eğitim kararsızlığı (NaN) nedeniyle tamamlanamadı" olarak, yapılan düzeltme girişimleriyle (gradyan biriktirme, blok düzeyinde gradient checkpointing) birlikte raporlanacak. Karşılaştırma 5 temel yöntem + E1 ile sürer.

### 2026-11-15 01:10 — P0 sonucu (erken çıkarım, P1 eğitimi sürerken)
- P0 eğitimi bitince (00:37) çıkarım ve değerlendirme elle, P1'i beklemeden çalıştırıldı (`loglar/pilot_P0_cikarim_erken.log`). Ayarlar değiştirilmedi; otomatik betik P1 sonrası aynı işlemi yeniden yapacak (aynı çıktı).
- P0 (n=8): AMF Dice 0,235±0,251; NSD 0,402; bulunan AMF 8/16; YP/hasta 1,12; taraf duyarlılığı 8/9, özgüllüğü 4/7. Karşılaştırma: M2 0,289 / 9/16 / 1,25 / 8/9 / 5/7; P-son 0,292 / 8/16 / 0,38 / 7/9 / 6/7.
- Yorum: P0, P-son tabanını hiçbir ölçütte belirgin biçimde geçmedi; ROI içindeki yanlış pozitifler arttı. n=8 olduğu için farklar keşifseldir.

## Aday modeller: F serisi (önceden kayıt, 15.11.2026 — eğitimden önce yazıldı)
**Dayanak (kat 0 doğrulama, M2 hata analizi, `kod/14_hata_analizi.py`, `analiz/M2_*`):**
- Gerçek AMF vokselleri M2'de şöyle tahmin ediliyor: %27,7 AMF, **%18,6 MF**, %53,7 arka plan. AMF–MF temas bölgesinde sınıf karışması var; bir hastada bulunan AMF'nin %80'i MF olarak işaretlenmiş.
- Kaçırılan 7 bileşenin medyan boyutu **40 voksel**; bulunanlarınki 147 voksel. Kaçırmanın ana nedeni boyut.
- 10 yanlış pozitif bileşenin 6'sı MF'den **>40 voksel uzakta**. Bunları P-son kuralı zaten siliyor.

**Adaylar (her biri tek bir hipotezi sınar):**
| Kod | Veri | Eğitici | Değişiklik | Sınanan hipotez |
|---|---|---|---|---|
| F1 | 505 | AMF_nnUNet | Bölge tabanlı çıktı: "foramen kompleksi" (MF∪AMF) ve "AMF" (sigmoid, nnU-Net bölge kaybı). Dışa aktarımda kompleks → MF, AMF → AMF | AMF'yi kompleksin bir alt bölgesi olarak modellemek, temas bölgesindeki MF–AMF yarışını azaltır ve AMF voksel duyarlılığını artırır |
| F2 | 505 | AMF_nnUNet_MIL | F1 + bileşen düzeyi MIL terimi: her gerçek AMF bileşeni için −log(maks p_AMF), ağırlık 0,2 (CATMIL'den alındı, ayarlanmadı) | Küçük bileşenleri bulma oranı artar |
| F3 | 501 | AMF_nnUNet_MIL | M2 + MIL (bölge yok) | Ablasyon: MIL'in katkısını F1'den ayırır |

**Ortak kurallar:**
- Ağ, plan, ön işleme ve bölme M2 ile aynı.
- 250 epok, son epok ağırlığı, ayna TTA, son işleme yok. Yalnızca kat 0 (keşif amaçlı; n=8).
- **Değerlendirme:** `kod/16_kapili_degerlendir.py` her model için iki çıktı üretir:
  - (a) ham çıktı,
  - (b) **MF kapısı** uygulanmış çıktı: modelin kendi tahmin ettiği MF'nin merkezine 96³ kutu konur, dışındaki AMF silinir (P-son kuralı, R=48, eğitim hastalarından seçildi).
- **Önceden tanımlı başarı ölçütü:** Kapılı aday, P-son'a (M2 + kapı) göre bulunan AMF bileşeni sayısını artırmalı ve hasta başına yanlış pozitif ≤ 0,5 kalmalı. Dice ve NSD ikincil ölçütler.
- **Yorum sınırı:** n=8 hastayla kesin istatistiksel iddia yok. Umut veren aday, makale aşamasında 5 kat ve kilitli testte doğrulanacak.
- **Ek referans (makale öncesi yapılacak):** nnU-Net ResEnc-L (Isensee ve ark. 2024). Hakem beklentisi; henüz çalıştırılmadı.

### 2026-11-15 10:20 — P1, F1 sonuçları ve F2 sorunu
| Kod | AMF Dice | AMF NSD | MF Dice | Bulunan AMF | YP/hasta | Taraf duy./özg. |
|---|---|---|---|---|---|---|
| M2 | 0,289 | 0,486 | 0,661 | 9/16 | 1,25 | 8/9, 5/7 |
| P-son | 0,292 | 0,482 | 0,661 | 8/16 | 0,38 | 7/9, 6/7 |
| P0 | 0,235 | 0,402 | 0,661 | 8/16 | 1,12 | 8/9, 4/7 |
| P1 | 0,248 | 0,387 | 0,661 | 6/16 | 0,38 | 5/9, 6/7 |
| **F1** | **0,296** | **0,518** | 0,631 | 8/16 | **0,25** | 8/9, 6/7 |
| F1K (MF kapısı) | 0,296 | 0,518 | 0,631 | 8/16 | 0,12 | 7/9, 6/7 |
- **Pilot (P0, P1):** İki aşamalı ROI yaklaşımı M2'yi ve P-son'u geçemedi. P1'de MF önseli bulma oranını düşürdü (6/16). Pilot hipotezi bu haliyle **reddedildi**.
- **F1:** Kapısız haliyle yanlış pozitifi M2'nin beşte birine indirdi (1,25 → 0,25). Bulma oranı P-son ile aynı; AMF NSD en yüksek. Bedeli MF Dice'ta −0,03. Önceden tanımlı başarı ölçütü (P-son'dan fazla AMF bulmak) **karşılanmadı**; yanlış pozitif ölçütü karşılandı.
- **F2:** Eğitim boyunca AMF pseudo Dice 0,00–0,06 aralığında kaldı (F1'de 0,25–0,42). Epok ~150'den sonra aralıklı NaN görüldü. MIL teriminin sigmoid bölge çıktısıyla birlikte kullanımı **kararsız**. Koşu protokol gereği tamamlanıp değerlendirilecek ve raporlanacak. Neden analizi ve olası düzeltme kullanıcıyla konuşulacak; sonuçlara bakılarak sessizce yeniden ayarlanmayacak.
- **F1 hata analizi** (`analiz/F1_hata_analizi.txt`): MF olarak tahmin edilen gerçek AMF voksel oranı %18,6'dan (M2) **%21,7'ye çıktı**. F1'in sınıf karışmasını azaltacağı hipotezi **desteklenmedi**. F1'in kazancı başka bir yerden geliyor: yanlış pozitif AMF bileşeni 10'dan 2'ye indi. Bunların 6'sı uzak bileşendi (M2'de 6, F1'de 1). Bu, önceden öngörülmemiş bir bulgu; keşifsel olarak raporlanacak.

### 2026-11-15 14:15 — F2 sonucu ve F3 ara durumu
- **F2: tamamen çöktü.** Hacmin büyük kısmı AMF olarak işaretlendi. Hasta başına yanlış pozitif bileşen 827, AMF ve MF Dice 0. MF kapısı uygulanınca, model MF de üretmediği için her şey silindi.
- **F3 (epok 155/250):** AMF pseudo Dice 0,01–0,13. Aynı epoklarda M2'de 0,18–0,38. NaN görülmedi ama MIL teriminin AMF öğrenmesini bozduğu anlaşılıyor.
- **Ara yorum:** Bileşen düzeyi MIL terimi (ağırlık 0,2, CATMIL'den aynen alındı), bu veride hem sigmoid hem softmax çıktıyla AMF öğrenmesini bozuyor. Olası neden: çok küçük bileşenlerde bileşen başına −log terimi, hacim ortalaması alınan temel kayba göre baskın hale geliyor. Bu bir **negatif sonuç** olarak raporlanacak. Daha düşük ağırlık ya da ısınma (warm-up) gibi düzeltmeler, kullanıcı onayıyla ve önceden kayıt altına alınarak denenebilir.
- F3 protokol gereği tamamlanacak (~15:45) ve değerlendirilecek.

### 2026-11-15 14:15 — M7: nnU-Net ResEnc-L referansı (kullanıcı kararı; önceden kayıt)
- **Gerekçe:** Isensee ve ark. MICCAI 2024 (arXiv 2404.09556), iyi ayarlanmış ResEnc U-Net'in güncel güçlü referans olduğunu gösteriyor; hakem beklentisi. Isensee ve ark. 2024'te (arXiv 2411.17213) ToothFairy2 CBCT yarışmasını kazanan model de ResEnc-L.
- **Plan:** `nnUNetv2_plan_experiment -d 501 -pl nnUNetPlannerResEncL` → `nnUNetResEncUNetLPlans`. 3d_fullres yapılandırması:
  - ResidualEncoderUNet, 6 aşama, yama 256×128×224, batch 2.
  - Ön işlenmiş veri M2 ile **aynı** (`nnUNetPlans_3d_fullres`); yeniden ön işleme yapılmadı.
- **Eğitim:** M2 ile aynı eğitici (`AMF_nnUNet`), 250 epok, son epok ağırlığı, kat 0. Değerlendirme `16_kapili_degerlendir.py` ile (ham + MF kapısı).
- **Not:** ResEnc ön ayarı normalde 1000 epok kullanır. Burada eşit bütçe ilkesi gereği 250 epok kullanılıyor; makalede bu belirtilecek.
- **Yürütme:** `kod/18_resencl_calistir.py`, F3 bitince başlar. Önce 2 epokluk kısa deneme (bellek ve hız kontrolü), ardından eğitim.

### 2026-11-15 18:15 — F3 doğrulaması ve GPU paylaşımı
- **F3 eğitimi tamamlandı (250 epok, NaN yok).** AMF pseudo Dice ilk 150 epokta düşük kaldı (0,01–0,13), son 50 epokta 0,17–0,35'e yükseldi; M2 düzeyine yaklaştı. Resmî değerlendirme bekleniyor.
- **Yavaşlama ve takılma:** 16:15'ten itibaren başka bir projenin eğitimleri aynı GPU'da çalışmaya başladı (~20 GB). F3'ün epok süresi 52 sn'den 125 sn'ye çıktı; tam hacim doğrulaması son hastada bellek taşması yüzünden takıldı. Eğitim sonucu (checkpoint_final) etkilenmedi.
- **Çözüm:** Doğrulama süreci durduruldu. `kod/19_f3_val_m7.sh` GPU boşalınca F3 doğrulamasını `--val` ile temiz bir süreçte yeniden yapar, ardından değerlendirir ve M7'yi başlatır. M7 (ResEnc-L, ~22 GB) başka bir işle aynı anda çalışamaz.

### 2026-11-16 18:42:56 — Deneyler kullanıcı kararıyla durduruldu
- **F3 (MIL, 501):** doğrulama ve değerlendirme tamamlandı (16.11 04:38).
  - F3: AMF Dice 0,213±0,164; MF Dice 0,680; bulunan AMF bileşeni 12/16; hasta başına YP 7,88; taraf duyarlılığı 9/9, özgüllüğü 0/7.
  - F3K (MF kapısı uygulanmış): AMF Dice 0,255; YP/hasta 3,88; taraf özgüllüğü 2/7.
  - Yorum: Duyarlılık arttı, ancak yanlış pozitifler kabul edilemez düzeyde. Önceden tanımlı başarı ölçütü (P-son'dan fazla AMF bulmak, YP artışı olmadan) karşılanmadı.
- **M7 (ResEnc-L):** kısa deneme başarılı (rc=0). Paylaşılan GPU'da epok süresi 10,4 sn. Tam eğitim 16.11 18:36'da başladı ve ilk epoklarda kullanıcı kararıyla kesildi. Klasör yarım: `AMF_nnUNet__nnUNetResEncUNetLPlans__3d_fullres/fold_0`; sonuç sayılmaz. Yeniden başlatılırsa sıfırdan çalıştırılacak.

### 2026-11-22 18:01:43 — M7 yeniden başlatıldı (kullanıcı: "devam et")
- Yarım klasör `D:\amf_deneyler\arsiv_hatali\M7_fold0_kullanici_durdurdu_20261116` altına taşındı.
- M7 sıfırdan başlatıldı: `kod/20_m7_devam.sh`. Kısa deneme 16.11'de geçtiği için tekrarlanmadı.
- Protokol değişmedi: 250 epok, son epok checkpoint'i, kat 0; değerlendirme ham ve MF kapılı.

### 2026-11-22 18:23 — M7 ertelendi; M8 (ResEnc-M) ön kaydı
- **Karar (kullanıcı):** M7 (ResEnc-L) makale aşamasına ertelendi. Gerekçe: 24 GB'lık kartta VRAM taşması nedeniyle epok başına ~207 sn (~14 saat); 4 epokta durduruldu. Klasör: `arsiv_hatali/M7_fold0_ertelendi_20261122`.
- **M8:** nnU-Net ResEnc-M ön ayarı (`nnUNetPlannerResEncM`, Isensee ve ark. 2024), değişiklik yapılmadan kullanıldı.
  - Mimari: ResidualEncoderUNet; patch 160×96×160, batch 2.
  - Ön işlenmiş veri M2 ile aynı (`nnUNetPlans_3d_fullres`). Trainer: AMF_nnUNet (250 epok, son checkpoint), kat 0, aynı değerlendirme (ham ve MF kapılı).
- **Rol:** Referans yöntem; önerilen bir yöntem değildir. Soru: daha güçlü ve güncel nnU-Net ön ayarı, AMF bulma ve yanlış pozitif sorununu M2'ye göre çözüyor mu?
  - M8 ≈ M2 çıkarsa: sorun kapasiteden kaynaklanmıyor; göreve özgü yöntem gerekçesi güçlenir.
  - M8 belirgin biçimde daha iyi çıkarsa: önerilen yöntemler ResEnc tabanına taşınmalıdır.
- **Sınırlılık:** Makalede ResEnc-L yerine ResEnc-M kullanıldığı açıkça belirtilecek. ResEnc-L, makale aşamasında donanım uygunsa çalıştırılacak.
- **Not:** M2 ile patch (160×96×160) ve batch (2) aynı; tek fark kodlayıcı mimarisi (rezidüel kodlayıcı, aşama başına blok sayısı 1-3-4-6-6-6).

### 2026-11-22 23:05 — M8 (ResEnc-M) sonucu
- **M8 ve M8K (kat 0, n=8):** AMF Dice 0,000; bulunan AMF bileşeni 0/16; hasta başına YP 0; taraf duyarlılığı 0/9, özgüllüğü 7/7. MF Dice 0,687±0,069 (şimdiye kadarki en yüksek değer; M2 0,661).
- **Eğitim gidişatı:** Eğitim sırasında raporlanan AMF Dice 250 epoğun hiçbirinde 0'ın üzerine çıkmadı.
- **Tam doğrulama:** Doğrulama kümesinde tek bir AMF vokseli tahmin edilmedi. Gerçek AMF voksellerinin %73,9'u arka plan, %26,1'i MF olarak tahmin edildi.
- **Yorum (gözlem):** Rezidüel kodlayıcılı ResEnc-M ön ayarı, M2 ile aynı patch, veri ve bütçeyle AMF sınıfını tamamen bıraktı (sınıf çöküşü). Ön kayıttaki iki senaryodan hiçbiri değil, daha kötü bir sonuç çıktı: sorun kapasite artışıyla çözülmüyor, aksine ağırlaşıyor.
- **Varsayım (doğrulanmadı):** Tek tohum ve tek kat sonucudur; tohuma bağlı bir çöküş olabilir. Makale aşamasında 5 katta tekrar edilmeden genelleme yapılmayacak.

### 2026-11-22 23:04 — Raporlama kararı ve F4 ön kaydı
- **Kullanıcı kararı:** Makalede ResEnc-L yerine ResEnc-M kullanılmasına ayrıca sınırlılık olarak değinilmeyecek. 22.11 18:30 kaydındaki "Sınırlılık" maddesi bu kararla geçersiz.
- **Kural (değişmedi):** M8 makale tablolarında yer alırsa sonucu olduğu gibi raporlanacak (AMF 0/16 dahil).
- **F4 tanımı:** `AMF_nnUNet_MIL005` = F3 ile aynı (501, 3d_fullres, 250 epok, son checkpoint, kat 0); tek fark MIL ağırlığı (0,2 yerine 0,05). Değerlendirme ham (F4) ve MF kapılı (F4K).
- **Hipotez:** Daha düşük MIL ağırlığı, F3'ün bulma kazancının bir kısmını korurken yanlış pozitif patlamasını azaltır.
- **Önceden belirlenen başarı ölçütü (F4K):** AMF bileşen duyarlılığı ≥10/16 ve hasta başına YP ≤1,0. Karşılanmazsa hipotez reddedilir.
- **Uyarı:** 0,05 değeri F3'ün fold-0 doğrulama sonucuna bakılarak seçildi. Bu nedenle sonuç keşifsel sayılacak; doğrulama makale aşamasında 5 katta ve kilitli testte yapılacak.

### 2026-11-23 02:50 — F4 sonucu
- **F4 (ham):** AMF Dice 0,293±0,188; MF Dice 0,672; bulunan AMF 11/16; hasta başına YP 2,88; taraf duyarlılığı 9/9, özgüllüğü 2/7.
- **F4K (MF kapılı):** AMF Dice 0,305±0,174 (kat 0'daki en yüksek değer); bulunan AMF 11/16; hasta başına YP 2,00; taraf duyarlılığı 9/9, özgüllüğü 4/7.
- **Ön kayıtlı ölçüt:** Duyarlılık ≥10/16 karşılandı; YP ≤1,0 karşılanmadı (2,00). **Hipotez önceden belirlenen ölçüte göre reddedildi.**
- **Gözlem:** F3K'ya göre bulma neredeyse aynı kaldı (12→11/16), YP yarıya indi (3,88→2,00).
  - YP'lerin 6/16'sı tek bir hastada (hasta_012).
  - Kaçırılan 5 bileşenin 4'ü, 5 küçük bileşen içeren tek bir hastada (hasta_009).
- **Durum:** Keşifsel bir ara sonuç; ana model seçilmedi.

### 2026-11-23 09:57 — F5 ön kaydı
- **Tanım:** `AMF_nnUNet_MIL005`, Dataset505 (F1 ile aynı bölge tabanlı etiketleme: kompleks=[1,2], amf=[1]).
  - MIL terimi AMF bölge kanalında (sigmoid), ağırlık 0,05.
  - Diğer her şey F1/F4 ile aynı: 3d_fullres, 250 epok, son checkpoint, kat 0.
  - Değerlendirme ham (F5) ve MF kapılı (F5K).
- **Hipotez:** Bölge tabanlı eğitimin YP kontrolü (F1) ile MIL teriminin bulma kazancı (F4) birleşir.
- **Önceden belirlenen başarı ölçütü (F5K):** AMF bileşen duyarlılığı ≥10/16 ve hasta başına YP ≤1,0.
- **Uyarı:** F2 (aynı tasarım, ağırlık 0,2) çökmüştü. Ağırlık F4 sonucuna bakılarak seçildi; sonuç keşifsel sayılacak.
- **Çökme ölçütü:** Değerlendirmede MF Dice <0,3 ya da hasta başına YP >20 ise "çöktü" olarak raporlanır.

### 2026-11-23 13:40 — F5 sonucu
- **F5 (ham):** AMF Dice 0,258±0,232; MF Dice 0,637; bulunan AMF 9/16; hasta başına YP 2,50; taraf duyarlılığı 8/9, özgüllüğü 3/7.
- **F5K (MF kapılı):** AMF Dice 0,252; bulunan AMF 8/16; hasta başına YP 0,75; taraf duyarlılığı 7/9, özgüllüğü 6/7.
- **Ön kayıtlı ölçüt:** YP ≤1 karşılandı; duyarlılık ≥10/16 karşılanmadı (8/16). **Hipotez reddedildi.** Çökme yok.
- **Gözlem:** F5K, F1K'dan (8/16, YP 0,12) iyi değil.
  - Eğitim sırasında raporlanan AMF bölge Dice'ı (0,36–0,42) tam doğrulama sonucunu öngörmedi.
  - Bölge tabanlı etiketlemeyle birleşince MIL terimi bulma kazancı sağlamadı.
- **Genel not (F1–F5):** Kat 0'da yalnızca 8 hasta ve 16 AMF bileşeni var; tek bir bileşen farkı duyarlılıkta 6 yüzde puanı ediyor. Bu ayrımla daha fazla ayar yapmak doğrulama kümesine aşırı uyum riski taşıyor.

### 2026-11-25 — Kullanıcı kararı: kat 0'da üstünlük hedefi; F6 ön kaydı
- **Kullanıcı kararı:** Özgünlük yalnızca veri kümesinden gelmeyecek; önerilen model var olan modellere üstün olmalı. Geliştirme, kat 0'da üstünlük sağlanana kadar kat 0'da sürecek. 5 katlı deneyler bundan sonra, makale deneyi olarak yapılacak.
- **Risk notu:** Kat 0'daki üstünlük keşifsel kabul edilecek, çünkü yöntem aynı 8 hastaya bakılarak geliştiriliyor. Kesin kanıt 5 kat ve kilitli testten gelecek.
- **Kat 0 üstünlük ölçütü (sonuç görülmeden yazıldı):**
  - **Birincil ölçüt: AMF bileşen F1 = 2TP/(2TP+FP+FN).** Var olan yöntemlerdeki değerler (kayıtlı sonuçlardan hesaplandı): M1 0,465; M2 0,514; M3 0,390; M4 0,457; M6 0,292; M8 0. Bizim önceki varyantlarımız: P-son 0,593; F1K 0,640; F4K 0,512.
  - **F6 başarılı sayılır, ancak:**
    - bileşen F1 ≥ 0,65 (önceki bütün yöntemlerin üstünde),
    - **ve** AMF Dice ≥ 0,289 (M2),
    - **ve** bileşen duyarlılığı ≥ 10/16.
- **F6 tanımı (iki aşamalı):**
  1. F4 (AMF_nnUNet_MIL005, kat 0, son checkpoint) olasılık haritası ve MF kapısı (F4K kuralı, R=48).
  2. Kapıdan geçen her AMF bileşeni (26-bağlantılı) için bir bileşen sınıflandırıcısı "gerçek AMF mi" kararını verir. Bileşenler bu karara göre tutulur ya da silinir.
- **Özellikler:**
  - hacim;
  - AMF olasılığının ortalaması ve en büyük değeri;
  - aynı taraftaki tahmini MF merkezine uzaklık ve üç eksendeki fark;
  - sınırlayıcı kutu boyutları ve uzama oranı;
  - görüntü yoğunluğunun ortalaması ve standart sapması;
  - o taraftaki bileşen sayısı;
  - bileşenin taraf içindeki olasılık sırası.
- **Sınıflandırıcı (önceden sabit):** scikit-learn RandomForest (500 ağaç, min_samples_leaf=2, class_weight="balanced", random_state=0).
- **Eşik:** Yalnızca eğitim adaylarında, hasta bazlı grup çapraz doğrulamasıyla, bileşen F1'i en büyük yapan değer seçilir. Doğrulama hastaları (kat 0'ın 8 hastası) sınıflandırıcıyı ya da eşiği hiçbir biçimde etkilemez.
- **Sızıntısız aday üretimi:**
  - Kat 0'ın 32 eğitim hastası, sabit tohumla (0) iki yarıya (A, B) bölünür.
  - F4 aynı ayarlarla A'da eğitilip B'de tahmin eder, B'de eğitilip A'da tahmin eder.
  - Bu iki eğitim nnU-Net'te kat 5 ve kat 6 olarak çalışır.
  - `splits_final.json` önce yedeklenir; kat 0–4 değişmeden kalır, kat 5 ve 6 sona eklenir.
  - Böylece 32 eğitim hastasının hepsi için, kendi verisini görmemiş bir modelden aday bileşen elde edilir.
- **Bilinen sınırlılık:** İç modeller 16 hastayla eğitiliyor; ana model 32 hastayla. Aday dağılımı bu yüzden tam aynı olmayabilir.

### 2026-11-26 — F6 sonucu
- **Aday üretimi:** İç kat 5 için 10,3 saat, iç kat 6 için 7,3 saat sürdü. GPU başka bir süreçle paylaşıldığı için epoklar yaklaşık 2 kat yavaştı.
- **Kontrol:** Sınıflandırıcı olmadan, yalnızca MF kapısıyla F4K birebir yeniden üretildi (AMF Dice 0,305; 11/16; YP/hasta 2,00). Boru hattı tutarlı.
- **Eğitim adayları (32 hasta):** 65 bileşen (28 gerçek, 37 YP); GT'de 59 bileşen var.
  - Eşik, eğitim içi grup çapraz doğrulamasıyla 0,40 seçildi.
  - Eğitim içi sonuç: F1 0,452'den 0,574'e çıktı; TP 28'den 27'ye, YP 37'den 8'e indi.
- **F6 (kat 0, 8 hasta):**
  - AMF Dice 0,294±0,192; MF Dice 0,672.
  - Bulunan AMF 8/16; YP/hasta 0,50; taraf duyarlılığı 8/9, özgüllüğü 5/7.
  - **Bileşen F1: 0,571.**
- **Ön kayıtlı ölçüt:**
  - F1 ≥ 0,65 sağlanmadı (0,571).
  - Dice ≥ 0,289 sağlandı.
  - Duyarlılık ≥ 10/16 sağlanmadı (8/16).
  - **Hipotez reddedildi.**
- **Gözlem:**
  - Sınıflandırıcı 12 YP'nin 8'ini sildi, ama 11 gerçek bileşenin 3'ünü de sildi: hasta_012'de 16 ve 6 voksellik, hasta_017'de 7 ve 10 voksellik bileşenler.
  - Ağırlıklı olarak hacme dayanıyor. Küçük gerçek AMF'ler ile küçük YP'ler bu özelliklerle ayrışmıyor.
  - Gerçek bileşenlerin medyan hacmi eğitimde 66,5, doğrulamada 22 voksel. Doğrulamadaki gerçek AMF'ler daha küçük; dağılım farkı var.
- **Not (şeffaflık):** Birincil ölçüt olarak bileşen F1, var olan yöntemlerin F1 değerleri hesaplandıktan sonra seçildi. Kat 0'da F1K'nın F1 üstünlüğü (0,640, M2'de 0,514) bu nedenle sonradan tanımlanmış bir ölçüte dayanıyor. 5 katta ölçüt önceden sabitlenecek.

### 2026-11-26 — Kullanıcı kararı ve F7 ön kaydı
- **Kullanıcı kararı:** 5 kata geçilmeyecek; model geliştirme kat 0'da sürecek.
- **F7 tanımı:** F6 ile aynı boru hattı. Tek fark: elle seçilmiş özellikler ve RandomForest yerine, adayın çevresindeki görüntüye bakan küçük bir 3B CNN yama sınıflandırıcısı.
  - **Gerekçe:** F6'da küçük gerçek AMF'ler ile küçük YP'ler hacim, olasılık ve konum özellikleriyle ayrışmadı. Görünüm bilgisi (kanal, kortikal açıklık) ayrımı sağlayabilir.
- **Girdi:** Bileşen ağırlık merkezinde 32³ voksel yama, 3 kanal:
  1. Hasta bazında z-skorlanmış görüntü.
  2. F4 AMF olasılığı.
  3. Bileşen maskesi.
- **Eğitim örnekleri:** Yalnızca kat 0'ın 32 eğitim hastası, iç kat 5/6 olasılık haritaları kullanılır.
  - Adaylar: MF kapısından sonra AMF olasılığı ≥0,5 ve ≥0,2 olan bölgelerin 26-bağlantılı bileşenleri. ≥0,2 düzeyi, örnek sayısını artırmak için eklendi.
  - Etiket: GT AMF ile örtüşme.
  - Doğrulama hastaları hiçbir biçimde kullanılmaz.
- **Ağ ve eğitim (önceden sabit):**
  - Ağ: 4 evrişim bloğu (16-32-64-128 kanal, BatchNorm, ReLU, maxpool), ardından global ortalama havuzlama ve tek çıkış.
  - Eğitim: AdamW (lr 1e-3, wd 1e-4), 60 epok, batch 32, sınıf dengeli BCE.
  - Artırma: 3 eksende rastgele çevirme ve yoğunluk ölçekleme (±%10).
  - Tohum 0.
- **Eşik:** Eğitim hastalarında 5 katlı hasta bazlı grup çapraz doğrulaması yapılır. Kat dışı olasılıklarla, ≥0,5 adayları üzerinde bileşen F1'i en büyük yapan eşik seçilir.
- **Doğrulama tahmini:** 5 katlı modelin ortalaması.
- **Başarı ölçütü:** F6 ile aynı: bileşen F1 ≥ 0,65, AMF Dice ≥ 0,289, duyarlılık ≥ 10/16.
- **Uyarı:** Yöntem F6'nın kat 0 hatalarına bakılarak tasarlandı; sonuç keşifsel sayılacak.

### 2026-11-26 — F7 sonucu
- **Sapma (kayıt):** Eğitimde ≥0,5 adayları yerine argmax AMF bileşenleri kullanıldı. Doğrulamada kullanılan aday tanımıyla (F6/F4K) aynı olması için böyle yapıldı. ≥0,2 adayları ön kayıttaki gibi eklendi.
- **Eğitim:** 154 örnek (66 gerçek), bunların 69'u argmax adayı.
  - İç çapraz doğrulamayla eşik 0,30 seçildi.
  - Eğitim içi sonuç: F1 0,452'den 0,520'ye çıktı (TP 26, YP 15).
- **F7 (kat 0):**
  - AMF Dice 0,296±0,187.
  - Bulunan AMF 10/16; YP/hasta 1,12; taraf duyarlılığı 8/9, özgüllüğü 4/7.
  - **Bileşen F1: 0,571.**
- **Ölçüt:**
  - Duyarlılık ≥10/16 ve Dice ≥0,289 sağlandı.
  - F1 ≥0,65 sağlanmadı.
  - **Hipotez reddedildi.**
- **Gözlem:**
  - F6 ile F1 aynı (0,571), ödünleşim farklı: F7 daha çok buluyor, daha çok YP bırakıyor.
  - hasta_017'nin 4 küçük gerçek AMF'si her iki sınıflandırıcıda da reddedildi (CNN olasılığı 0,07–0,22).
  - YP'lerin çoğu hasta_012 ve hasta_039'da kaldı.
  - İç modeller eğitim hastalarındaki 59 GT bileşenin yalnızca 28'ini aday olarak üretiyor. Darboğaz eleme değil, birinci aşamanın küçük AMF'leri bulması.
- **Genel not:** Kat 0'da şimdiye kadar F1–F7 denendi. Her ek deneme, 8 hastalık doğrulamaya dayalı seçilim yanlılığını artırıyor.

### 2026-11-26 — F8 ön kaydı (model topluluğu, eğitim yok)
- **Tanım:** F1 (bölge tabanlı, YP kontrolü en iyi) ve F4 (MIL, bulma en iyi) kat 0 modellerinin olasılıkları ortalanır. Yeni eğitim yok, ayarlanabilir parametre yok.
  - p_kompleks = ort(F4 p_AMF + p_MF, F1 sigmoid kompleks).
  - p_amf = ort(F4 p_AMF, F1 sigmoid amf).
- **Etiketleme:**
  - p_kompleks ≥ 0,5 ise foramen; içinde p_amf ≥ 0,5 ise AMF, değilse MF.
  - Ardından aynı MF kapısı (R=48) uygulanır.
- **Ölçüt:** F6/F7 ile aynı: bileşen F1 ≥ 0,65, AMF Dice ≥ 0,289, duyarlılık ≥ 10/16.
- **Uyarı:** F1 ve F4 kat 0 sonuçlarına bakılarak seçildi; keşifsel.

### 2026-11-26 — F8 sonucu
- **F8 (F1+F4 olasılık ortalaması ve MF kapısı, kat 0):**
  - AMF Dice 0,310±0,203 (kat 0'daki en yüksek); NSD 0,598; HD95 medyanı 11,9.
  - Bulunan AMF 10/16; YP/hasta 0,62; taraf duyarlılığı 9/9, özgüllüğü 5/7; MF Dice 0,666.
  - **Bileşen F1: 0,645** (TP 10, FN 6, YP 5).
- **Ölçüt:**
  - Duyarlılık ≥10/16 ve Dice ≥0,289 sağlandı.
  - F1 ≥0,65 **sağlanmadı** (0,645; tek bir YP eksik olsaydı 0,667 olurdu).
  - **Ön kayıtlı ölçüte göre hipotez reddedildi.** Ölçüt sonradan gevşetilmeyecek.
- **Gözlem:** Üç ölçütü birlikte en iyi dengeleyen kat 0 modeli. Var olan yöntemlerden bileşen F1'de yüksek (M2 0,514).
- **Hasta bazlı AMF Dice farkı (Wilcoxon, n=8):** M2'ye göre +0,020 (p=0,74); M1'e göre +0,042 (p=0,25). Anlamlı değil.

### 2026-11-26 — Kullanıcı kararı ve F9 ön kaydı
- **Kullanıcı kararı:** F8 dondurulmayacak; geliştirme kat 0'da sürecek.
- **F9 tanımı:** F8 + M1 (nnU-Net 2B, kat 0 son checkpoint). Üç modelin olasılıkları eşit ağırlıkla ortalanır. Eğitim ve ayar yok.
  - p_kompleks = ort(F4 p_AMF+p_MF, F1 sigmoid kompleks, M1 p_AMF+p_MF).
  - p_amf = ort(F4 p_AMF, F1 sigmoid amf, M1 p_AMF).
  - Etiketleme ve MF kapısı F8 ile aynı.
- **Gerekçe:** 2B model kesit tabanlı çalıştığı için 3B modellerden farklı hata yapıyor. M1 kat 0'da 10/16 AMF buldu.
- **Ölçüt:** Değişmedi: bileşen F1 ≥ 0,65, AMF Dice ≥ 0,289, duyarlılık ≥ 10/16.
- **Uyarı:** M1, kat 0 sonucuna bakılarak seçildi. Kat 0'daki 9. deneme; keşifsel.

### 2026-11-26 — F9 sonucu
- **F9 (F1+F4+M1 ortalaması ve MF kapısı, kat 0):**
  - AMF Dice 0,277±0,216; NSD 0,499; HD95 medyanı 11,5.
  - Bulunan AMF 9/16; YP/hasta 0,25; taraf duyarlılığı 8/9, özgüllüğü 6/7; MF Dice 0,690.
  - **Bileşen F1: 0,667** (TP 9, FN 7, YP 2).
- **Ölçüt:**
  - F1 ≥0,65 sağlandı.
  - Dice ≥0,289 sağlanmadı (0,277).
  - Duyarlılık ≥10/16 sağlanmadı (9/16).
  - **Hipotez reddedildi.**
- **Gözlem:**
  - 2B modelin eklenmesi topluluğu daha temkinli yaptı: YP 0,62'den 0,25'e indi, ama hasta_011'deki AMF kaçtı ve Dice düştü.
  - F8'e göre AMF Dice farkı −0,033 (p=0,38).
  - Topluluklar bulma–YP ödünleşim eğrisi üzerinde yer değiştiriyor; üç ölçütü birlikte karşılayan bir nokta henüz yok. F8 en dengeli model olmayı sürdürüyor.

### 2026-11-26 — F10 ön kaydı (kullanıcı onayıyla eğitim)
- **Tanım:** `AMF_nnUNet_MIL005_AMFOdak` = F4 ile aynı (501, 3d_fullres, MIL 0,05, 250 epok, son checkpoint, kat 0). Tek fark yama örneklemesi.
  - Ön plan zorunlu yamalarda (batch 2'de her batch'in 1 örneği), hastada AMF varsa 0,5 olasılıkla AMF merkezli yama seçilir. Diğer durumlarda nnU-Net'in olağan seçimi (MF ve AMF arasında eşit) geçerlidir.
  - **Düzeltme:** Önceki mesajda AMF merkezli yama payı "yaklaşık %16" diye yazılmıştı. Kod incelemesinde doğru değerin yaklaşık %25 olduğu görüldü (zorunlu yama payı %50 × AMF seçilme olasılığı 0,5). F10'da bu pay yaklaşık %37,5 olur; birim testinde zorunlu yamaların %76'sı AMF merkezliydi (beklenen %75).
- **Hipotez:** Küçük AMF'lerin eğitimde daha sık görülmesi, ilk aşamanın bulma oranını artırır.
- **Birincil değerlendirme (F10T):** F8 kuralıyla F1+F10 olasılık ortalaması ve MF kapısı.
- **İkincil değerlendirmeler:** F10 (ham) ve F10K (MF kapılı).
- **Ölçüt:** Değişmedi: bileşen F1 ≥ 0,65, AMF Dice ≥ 0,289, duyarlılık ≥ 10/16.
- **Uyarı:** Kat 0'daki 10. deneme; keşifsel. q=0,5 önceden seçildi; ayarlanmayacak.

### 2026-11-27 — F10 sonucu (kat 0, n=8, keşifsel; tam doğrulama kümesi)
- Eğitim 3,55 saat; kısa deneme rc=0; tüm adımlar rc=0.
- F10 (ham): AMF Dice 0,244±0,220; 11/16; YP/hasta 3,38; bileşen F1 0,407.
- F10K (MF kapılı): AMF Dice 0,273±0,199; 11/16; YP/hasta 2,00; F1 0,512 (F4K ile aynı tespit, Dice 0,305→0,273 düştü).
- **F10T (birincil, F1+F10 topluluğu + MF kapısı): AMF Dice 0,274±0,231; 9/16; YP/hasta 0,62; F1 0,600; MF Dice 0,656; taraf 9/9, 5/7.**
- Ön kayıtlı ölçüt (F1 ≥ 0,65, Dice ≥ 0,289, ≥ 10/16): **karşılanmadı** (üçü de).
- Eşleşmiş Wilcoxon (AMF Dice, n=8): F10T vs F8 p=0,023 (F10T daha düşük); F10T vs M2 p=0,69; F10K vs F8 p=0,31. Çoklu karşılaştırma düzeltmesi yapılmadı.
- Yorum: AMF odaklı örnekleme hipotezi (küçük AMF tespitini artırır) desteklenmedi; tespit artmadı, YP ve Dice kötüleşti. F8 en dengeli aday olarak kalıyor.

### 2026-11-27 — Hata analizi (kat 0 doğrulama, 8 hasta, 16 GT AMF bileşeni; tam doğrulama kümesi; ayar yapılmadı)
- GT bileşeni çevresinde (2 voksel genişletme) en yüksek AMF olasılığı, F4 (iç kat k0 olasılıkları) ve F1 için ayrı ayrı bakıldı.
- 8 bileşeni iki model de güvenle görüyor (p ≈ 1).
- 4 bileşeni yalnız F4 görüyor, F1 görmüyor (hasta_006 #2, hasta_011 #1, hasta_028 #1–#2); ortalama 0,5 sınırında kalıyor.
- 4 bileşeni hiçbir model görmüyor (p ≤ 0,001): hepsi hasta_009'da, 6–40 voksel.
- GT ile örtüşmeyen ort ≥ 0,5 bileşenlerinin çoğu da tek modelin gördüğü (ort = 0,5) bileşenler.
- Sonuç (gözlem): mevcut modellerle ulaşılabilecek tavan yaklaşık 12/16; asıl karar sorunu iki modelin uyuşmadığı bileşenler.
- Not: 16 bileşenin 5'i tek hastada (hasta_009); bileşen duyarlılığı bu hastaya çok duyarlı. Ölçüt veya bileşen tanımı değiştirilmeyecek.

### 2026-11-27 — Kullanıcı kararı ve F11/F12 ön kaydı (sonuçlar görülmeden)
Kullanıcı kararı: "F11 sonra F12". Gerekçe: hata analizi (yukarıda); karar sorunu F4–F1 uyuşmazlık bileşenleri.
Başarı ölçütü değişmedi: bileşen F1 ≥ 0,65 VE AMF Dice ≥ 0,289 VE duyarlılık ≥ 10/16 (kat 0, 8 doğrulama hastası). Aynı 8 hastada çok sayıda değerlendirme yapıldığı için sonuçlar keşifseldir; nihai kanıt 5 kat ve kilitli testtir.

**F11 — üç modelli ortalama (eğitim/ayar yok).** pk = (F4[1]+F4[2] + F1[0] + F10[1]+F10[2]) / 3; pa = (F4[1] + F1[1] + F10[1]) / 3; pk ≥ 0,5 ön plan, ayrıca pa ≥ 0,5 ise AMF; ardından MF kapısı (R = 48), F8 ile aynı. F4 = F6_olasilik/k0, F1 = F8_F1olasilik, F10 = F10_olasilik. Betik: kod/31_f11_topluluk.py.

**F12 — uyuşmazlık hakemi.**
- Aday bileşenler: M = (max(F4[1], F1[1]) ≥ 0,5) ∩ MF kapısı; 26-bağlantılı bileşenler. MF kapısı ve MF etiketi F8 kuralıyla (iki model ortalaması) üretilir.
- Uzlaşı bileşeni: bileşen içinde F4[1] ≥ 0,5 ve F1[1] ≥ 0,5 olan en az bir voksel varsa → doğrudan kabul.
- Uyuşmazlık bileşeni (yalnız bir model ≥ 0,5): RandomForest hakemi karar verir (500 ağaç, min_samples_leaf=2, class_weight=balanced, random_state=0). Özellikler: hacim, F4 ort/maks, F1 ort/maks, gören model, MF merkezine uzaklık, sınırlayıcı kutu boyutları, uzama, yoğunluk ort/std, taraftaki aday sayısı.
- Hakem eğitimi yalnız kat 0'ın 32 eğitim hastasında: iç kat 5/6 olasılıkları (F4: mevcut F6_olasilik/k5,k6; F1: yeni eğitilecek F1 kat 5 ve 6 modelleri). Etiket: bileşen bir GT AMF bileşeniyle örtüşüyorsa gerçek.
- Eşik: GroupKFold(5) (hasta grubu) OOF olasılıklarıyla, 0,05–0,95 aralığında, iç eğitim kümesinin tamamında (uzlaşı bileşenleri kabul edilmiş haliyle) bileşen F1'ini en yükselten değer; eşitlikte yüksek eşik.
- Doğrulama: son model 32 hastanın tümünde eğitilir, kat 0 doğrulama hastalarına bir kez uygulanır. Son AMF maskesi = M ∩ kabul edilen bileşenler; MF = F8 MF etiketi eksi AMF.
- Durma kuralı: iç kümede gerçek uyuşmazlık bileşeni < 5 ise hakem eğitilmez, F12 "eğitilemedi" olarak raporlanır (yedek ayar yapılmaz).
- Betikler: kod/32_f12_calistir.sh, kod/33_f12_hakem.py.

### 2026-11-27 — F11 sonucu (kat 0, n=8, keşifsel)
- F11 (F1+F4+F10 ortalaması + MF kapısı): AMF Dice 0,291±0,195; 11/16; YP 7 (0,88/hasta); bileşen F1 0,647; MF Dice 0,669; taraf 9/9, 5/7.
- Ölçüt: Dice ≥ 0,289 ✓, duyarlılık ≥ 10/16 ✓, F1 ≥ 0,65 ✗ (0,647). **Ölçüt karşılanmadı**; eşik gevşetilmedi.
- Wilcoxon AMF Dice: F11 vs F8 p=0,55; F11 vs M2 p=0,95 (anlamlı fark yok).

### 2026-11-27 — F12 sonucu (kat 0, n=8, keşifsel)
- Kesinti: F1 iç kat 5 eğitimi 12:26 civarı dış nedenle durdu (hata kaydı yok); checkpoint_latest'ten devam edildi, 250 epoch tamamlandı. Kat 6 kesintisiz.
- İç küme (32 hasta, iç kat 5/6): 68 aday; uzlaşı 20 (15 gerçek), uyuşmazlık 48 (17 gerçek) → durma kuralı tetiklenmedi. GT bileşen 59.
- İç küme: yalnız uzlaşı F1 0,359; tüm adaylar F1 0,468; OOF eşik 0,65 ile F1 0,543 (TP 25, YP 8).
- En önemli özellikler: hacim, F4 maks, yoğunluk std, z boyutu, F4 ort. F1 olasılık özellikleri neredeyse önemsiz (uyuşmazlıkta F1 ≈ 0).
- **Doğrulama (8 hasta): AMF Dice 0,351±0,196; 9/16; YP 1 (0,12/hasta); bileşen F1 0,692; MF Dice 0,665; taraf 8/9, 6/7.**
- Ölçüt: F1 ≥ 0,65 ✓, Dice ≥ 0,289 ✓, duyarlılık ≥ 10/16 ✗ (9/16). **Ölçüt karşılanmadı.** Eşik doğrulamaya göre değiştirilmedi (hasta_028'deki 22 vokselli gerçek bileşen 0,565 olasılıkla eşiğin altında kaldı; bu bilgi ayar için kullanılmayacak).
- Wilcoxon AMF Dice: F12 vs F8 p=0,20; vs F11 p=0,25; vs M2 p=0,74 (anlamlı değil).
- Gözlem: F12, M2'ye göre F1 (0,692 / 0,514) ve Dice'ta (0,351 / 0,289) yüksek, duyarlılıkta eşit (9/16); farklar n=8'de istatistiksel olarak doğrulanmadı.

### 2026-11-27 — İç küme aday tavanı analizi (yalnız 32 eğitim hastası, iç kat 5/6; doğrulama kullanılmadı)
- GT bileşen 59; MF kapısı içinde 58.
- max(F4, F1) aday eşiğine göre ulaşılan GT: 0,5 → 29; 0,3 → 31; 0,2 → 32; 0,1 → 33; 0,05 → 35 (aday sayısı 68 → 97).
- Yorum: modeller yaklaşık ikili olasılık üretiyor; GT'nin ~%40'ı (≥ 23) iki modelde de görünmez. Aday eşiğini düşürmenin tavanı sınırlı.

### 2026-11-27 — Kullanıcı kararı "Geliştirmeye devam" ve F13 ön kaydı (sonuç görülmeden)
- F13 = F12, tek fark: aday maskesi M = (max(F4[1], F1[1]) ≥ t_aday) ∩ MF kapısı. Uzlaşı tanımı (iki model ≥ 0,5) ve özellikler F12 ile aynı.
- t_aday ∈ {0,5; 0,3; 0,2; 0,1; 0,05}: her biri için F12'deki gibi GroupKFold(5) OOF + hakem eşiği seçilir; iç küme bileşen F1'i en yüksek t_aday seçilir (eşitlikte yüksek t). Tüm seçimler yalnız iç kümede.
- Doğrulamaya bir kez uygulanır; ölçüt değişmedi (F1 ≥ 0,65, Dice ≥ 0,289, ≥ 10/16). Durma kuralı F12 ile aynı.
- Not: Bu aday F12 doğrulama sonucu görüldükten sonra tasarlandı (bulma oranı eksiği); seçimler iç kümede yapılsa da bu bir sonradan-tasarım riskidir ve raporda belirtilecek.
- Ek (yalnız iç küme): ulaşılan ve ulaşılamayan GT bileşenlerinin voksel boyutları raporlanır.
- Betik: kod/34_f13_hakem.py.

### 2026-11-27 — F13 sonucu (kat 0, n=8, keşifsel)
- İç küme GT boyutu (voksel): t=0,05 adaylarıyla ulaşılan n=35, medyan 162 (17–504); ulaşılamayan n=24, medyan 27 (1–467). Ulaşılamayanlar çoğunlukla çok küçük.
- İç küme seçimi: t_aday 0,5 → F1 0,543; 0,3 → 0,557; 0,2 → 0,540; 0,1 → 0,533; 0,05 → 0,553. **Seçilen: t_aday 0,3, hakem eşiği 0,5.** Adaylar arası iç F1 farkı küçük (≤ 0,024); seçim gürültüye duyarlı.
- **Doğrulama (8 hasta): AMF Dice 0,370±0,160; 10/16; YP 3 (0,38/hasta); bileşen F1 0,690; AMF NSD 0,672; MF Dice 0,665; taraf 9/9, 5/7.**
- Ön kayıtlı ölçüt: F1 ≥ 0,65 ✓, Dice ≥ 0,289 ✓, ≥ 10/16 ✓ → **kat 0'da karşılanan ilk aday.**
- Wilcoxon AMF Dice (n=8, düzeltmesiz): vs M2 p=0,31; vs M1 p=0,11; vs F8 p=0,078; vs F12 p=0,74. Mevcut yöntemlere karşı istatistiksel üstünlük gösterilmedi.
- Sınırlılıklar: (1) F13, F12 doğrulama sonucu görüldükten sonra tasarlandı; (2) aynı 8 hastada ~13 aday değerlendirildi (seçim yanlılığı); (3) duyarlılık ölçütü sınırda (10/16). Bu sonuç keşifseldir; kanıt değeri 5 kat ve kilitli testten gelecektir.

### 2026-11-27 — Kullanıcı kararı: F13 donduruldu, 5 kat deneyleri başlıyor (ön kayıt, sonuç görülmeden)
Kullanıcı: "tamamdır o zaman bir an evvel başla deneysel çalışmalara". Referans kümesi: M2 (nnU-Net 3B), M1 (nnU-Net 2B), M8 (nnU-Net ResEnc-M). M7 bu aşamada yok.

**Donmuş F13 tarifi (her katta aynen):**
- F4 = nnU-Net 3d_fullres, Dataset501, AMF_nnUNet_MIL005; F1 = nnU-Net 3d_fullres, Dataset505, AMF_nnUNet; 250 epoch, checkpoint_final.
- Füzyon, MF kapısı (R=48), aday maskesi max(F4[1], F1[1]) ≥ **0,3**, uzlaşı kuralı (iki model ≥ 0,5), 14 özellik, RF (500 ağaç, min_samples_leaf=2, balanced, random_state=0), hakem eşiği **0,5**: kat 0'daki değerler **sabit**; katlarda yeniden seçim yapılmaz.
- Hakem her dış kat k için yalnız o katın 32 eğitim hastasından, iç yarı modellerinin olasılıklarıyla eğitilir.
- İç bölme (kat 0'daki 5/6 ile aynı yordam): kat k'nın eğitim listesi sıralanır, random.Random(0).shuffle, ilk 16 = A, son 16 = B. splits_final.json'a eklenir: kat 1 → indeks 7 (A eğitim, B doğrulama) / 8 (tersi); kat 2 → 9/10; kat 3 → 11/12; kat 4 → 13/14. Dataset501 ve Dataset505'e aynı bölmeler (yedekli).
- Kat 0 sonucu mevcut F13 sonucudur (aynı tarif); yeni hat kat 0'da yeniden çalıştırılıp aynı sonucu verdiği doğrulanır.

**Ablasyonlar (ek eğitim yok, aynı modellerden):** F4K (F4 + MF kapısı), F8 (füzyon + kapı), F13-U (yalnız uzlaşı bileşenleri), F13.

**Referanslar:** M1, M2, M8 katlar 1–4 (kat 0 mevcut); ham çıktı ve MF kapılı (K) sürüm.

**Değerlendirme:** 40 hasta (5 kat birleşik) ve ayrıca katlar 1–4 (32 hasta; geliştirmede kullanılmamış, yanlılıktan arınmış tahmin).
- Birincil: bileşen F1 (havuzlanmış) ve hasta başına AMF Dice. İkincil: duyarlılık, YP/hasta, NSD, HD95, MF Dice, taraf düzeyi.
- İstatistik: hasta düzeyinde eşleşmiş Wilcoxon (AMF Dice), hasta düzeyinde bootstrap %95 GA (10 000 tekrar; F1 ve Dice farkı), Holm düzeltmesi (F13 vs M1, M2, M8).
- Kilitli test (10 hasta) yalnız 5 kat tamamlandıktan ve son seçim yapıldıktan sonra bir kez.

**Sıra:** her kat için F4, F1, F4 iç×2, F1 iç×2, M2 → F13 hattı; katlar 1–4 bitince M1 ve M8 (katlar 1–4).

### 2026-11-28 — Genel F13 hattı (kod/35_f13_kat.py) kat 0 yeniden üretim kontrolü
- F13R_kat0, F8R_kat0 hasta başına ölçütlerde F13_kat0 ve F8_kat0 ile birebir aynı (fark 0). F4KR_kat0: AMF ölçütleri aynı, MF Dice en fazla 0,0001 fark (tahmin kaynağı: nnU-Net doğrulama klasörü yerine olasılıklı tahmin çıktısı).
- Yeni ablasyon F13U (yalnız uzlaşı, kat 0): AMF Dice 0,314; 8/16; YP 1; bileşen F1 0,640.
- 5 kat kuyruğu (kod/36_bes_kat.sh) 2026-11-27 23:47'de başladı (bağımsız işlem; yeniden başlatılabilir).

### 2026-11-29 — 5 kat: hata ve düzeltme; M2 kat 1 gözlemi
- **Hata (kod):** kod/36_bes_kat.sh tahmin çıktı yolunda `\$1` kaçışı nedeniyle F4 ve F1 olasılık tahminleri aynı klasöre (`bes_kat/olasilik$1`) yazıldı; F1 (sonra çalıştığı için) F4'ün üzerine yazdı. Sonuç: kat 1 F13 hattı F4 olasılıklarını bulamadı (rc=1); değerlendirme yapılmadı, sonuç üretilmedi.
- **Düzeltme:** Kuyruk 10:10'da durduruldu (F1 kat 2 eğitimi ~219. epoch'ta kesildi; checkpoint_latest'ten devam edecek). Klasördeki dosyaların F1 çıktısı olduğu doğrulandı (2 kanal; k1 8, k7 16, k8 16 hasta) ve `olasilik/F1` altına taşındı. Yol düzeltildi (ileri eğik çizgi). F4 tahminleri yeniden üretilecek. Eğitimler etkilenmedi.
- **Gözlem (M2 kat 1, değiştirilmeden raporlanır):** Standart nnU-Net 3B (M2) kat 1'de AMF'yi öğrenemedi: eğitim sırasında AMF sözde Dice ~0,53'ten ~150. epoch civarında 0'a düştü ve sonunda 0 kaldı; checkpoint_final 8 doğrulama hastasında hiç AMF tahmin etmedi (AMF Dice 0,000; 0/12; MF Dice 0,738). Aynı kattaki F4 (MIL terimli) AMF sözde Dice'ı ~0,47–0,55'te korudu. Protokol gereği checkpoint_final kullanılır; yeniden eğitim veya checkpoint seçimi yapılmayacak. Bu, standart nnU-Net'in küçük sınıfta kararsızlığına dair bir bulgu olarak raporlanacak.

### 2026-11-29 — 5 kat: dış kat 1 sonuçları (n=8 hasta, 12 GT AMF bileşeni; tek kat, yalnız eğilim)
- Hata düzeltmesinden sonra F4 olasılıkları yeniden üretildi; F13 hattı 11:32'de rc=0 ile bitti. İç küme (k7+k8, 32 hasta): 90 aday, uzlaşı 12, uyuşmazlık 78 (25 gerçek); GT 63 → hakem eğitildi (durma kuralı tetiklenmedi).

| Yöntem | AMF Dice | AMF NSD | MF Dice | Bulunan | YP | Bileşen F1 |
|---|---|---|---|---|---|---|
| M2 | 0,000 | 0,000 | 0,738 | 0/12 | 0 | 0,000 |
| M2K | 0,000 | 0,000 | 0,738 | 0/12 | 0 | 0,000 |
| F4K | 0,494 | 0,831 | 0,733 | 9/12 | 6 | 0,667 |
| F8 | 0,464 | 0,810 | 0,739 | 9/12 | 2 | 0,783 |
| F13U | 0,530 | 0,837 | 0,739 | 9/12 | 2 | 0,783 |
| F13 | 0,534 | 0,851 | 0,739 | 9/12 | 4 | 0,720 |

- Gözlem: bu katta hakem yeni gerçek bileşen bulmadı (9/12 → 9/12), 2 YP ekledi; bileşen F1'de F13U ve F8 > F13. AMF Dice/NSD'de F13 en yüksek, ancak F13U'ya farkı küçük. Bu, kat 0'daki "hakem kazanç sağlar" bulgusunu bu katta desteklemiyor; olumsuz sonuç olarak kaydedilir. Karar 5 kat havuzunda önceden kayıtlı analizle verilecek; ayar değişikliği yapılmayacak.

### 2026-11-29 — Elektrik kesintisi (14:22) ve devam
- Kesinti anında M2 kat 2 eğitimi 169. epoktaydı. checkpoint_latest (epok 150, 14:08 yazılmış) sağlam yüklendi; başka dosya yazımı yoktu. Kuyruk 16:07'de yeniden başlatıldı; tamamlanan adımlar atlandı, M2 kat 2 `--c` ile epok 150'den devam ediyor (epok 150–169 yeniden koşulur). Protokol ayarlarında değişiklik yok.

### 2026-11-29 — İkinci elektrik kesintisi (~22:20) ve devam
- Kesinti anında F1 iç model (Dataset505, fold 9) 90. epoktaydı; checkpoint_latest (epok 50) sağlam yüklendi. Kuyruk 23:50'de yeniden başlatıldı; F1 fold 9 `--c` ile epok 50'den devam ediyor (epok 50–90 yeniden koşulur). Ayarlarda değişiklik yok.

### 2026-11-30 — 5 kat: dış kat 2 sonuçları (n=8, 17 GT AMF bileşeni) ve kat 0–2 havuzu
| Yöntem | AMF Dice | AMF NSD | MF Dice | Bulunan | YP | Bileşen F1 |
|---|---|---|---|---|---|---|
| M2 (=M2K) | 0,394 | 0,692 | 0,719 | 9/17 | 5 | 0,581 |
| F4K | 0,359 | 0,656 | 0,716 | 10/17 | 13 | 0,500 |
| F8 | 0,332 | 0,633 | 0,725 | 8/17 | 6 | 0,516 |
| F13U | 0,373 | 0,669 | 0,725 | 8/17 | 2 | 0,593 |
| F13 | 0,371 | 0,668 | 0,725 | 9/17 | 3 | 0,621 |

- Bu katta M2 AMF Dice'ta F13'ten yüksek (0,394 > 0,371); bileşen F1'de F13 yüksek (0,621 > 0,581). Hakem +1 gerçek, +1 YP.
- **Kat 0–2 havuzu (24 hasta; keşifsel ara bakış, karar 5 kat sonunda):** AMF Dice / bulunan / YP / F1 — M2 0,228 / 18/45 / 15 / 0,462; F4K 0,386 / 30/45 / 35 / 0,545; F8 0,369 / 27/45 / 13 / 0,635; F13U 0,406 / 25/45 / 5 / 0,667; F13 0,425 / 28/45 / 10 / 0,675. Wilcoxon (AMF Dice, düzeltmesiz): F13–M2 p=0,013; F13U–M2 p=0,023; F13–F13U p=0,237; F13–F8 p=0,005.
- **Gözlem — standart eğitimde AMF çöküşü:** Kat 2 iç küme uzlaşısı 0 çıktı; nedeni iki iç F1 modelinin (Dataset505 fold 9 ve 10) AMF bölgesini öğrenememesi (AMF sözde Dice ~0,44'ten ~epok 60–150'de 0'a düştü; checkpoint_final tüm iç adaylarda f1_maks=0). Fold 9'daki çöküş elektrik kesintisinden önce başladı (kesintiyle ilgisiz). Tüm koşuların son AMF sözde Dice taraması: MIL terimsiz eğitimler (AMF_nnUNet) 12 koşunun 5'inde çöktü (M2: fold 1; F1: iç fold 6, 7, 9, 10), MIL terimli F4 9 tamamlanmış koşuda hiç çökmedi. Dolayısıyla F13 hakemi kat 0'da (k6) ve kat 1'de (k7) yarı, kat 2'de tamamen çökmüş F1 iç modeliyle eğitildi; dış F1 modelleri (kat 0–2) çökmedi. Protokol gereği yeniden eğitim yapılmaz; donmuş tarif aynen uygulanır. Bu durum hakemin katlar arası tutarsızlığının olası nedeni olarak tartışmada raporlanacak.

### 2026-11-30 — Dış F1 kat 3 çöktü (gözlem, değişiklik yok)
- F1 (Dataset505, AMF_nnUNet) dış kat 3: AMF bölgesi sözde Dice ~epok 100'den itibaren 0,0 (son: 0,0); kompleks bölgesi 0,71. Böylece MIL terimsiz koşularda çöküş 14'te 6 (M2 fold 1; F1 fold 3, 6, 7, 9, 10); F4 (MIL) 10/10 kararlı.
- Beklenen etki: kat 3'te F1 AMF kanalı ~0 olacağından füzyon AMF'si (pa = (F4+F1)/2 ≥ 0,5) ve uzlaşı bileşenleri neredeyse hiç oluşmayacak; F8 ve F13U'nun AMF'si boşa yakın, F13 yalnız hakem kararına dayanacak. Donmuş tarif aynen uygulanır ve sonuç olduğu gibi raporlanır; yeniden eğitim yok.

### 2026-12-01 — 5 kat: dış kat 3 sonuçları (n=8, 14 GT AMF bileşeni) ve kat 0–3 havuzu
| Yöntem | AMF Dice | AMF NSD | MF Dice | Bulunan | YP | Bileşen F1 |
|---|---|---|---|---|---|---|
| M2 | 0,395 | 0,589 | 0,718 | 7/14 | 14 | 0,400 |
| F4K | 0,386 | 0,597 | 0,714 | 9/14 | 26 | 0,367 |
| F8 | 0,292 | 0,458 | 0,697 | 6/14 | 9 | 0,414 |
| F13U | 0,000 | 0,000 | 0,697 | 0/14 | 0 | 0,000 |
| F13 | 0,286 | 0,451 | 0,701 | 6/14 | 7 | 0,444 |

- Dış F1 kat 3 çöktüğü için uzlaşı bileşeni oluşmadı (F13U = 0/14, beklenen). F13'teki 6 bileşenin tamamı hakem kararıyla geldi; AMF Dice'ta M2 önde, bileşen F1'de F13 önde.
- **Kat 0–3 havuzu (32 hasta; ara bakış):** AMF Dice / bulunan / YP / F1 — M2 0,270 / 25/59 / 29 / 0,442; F4K 0,386 / 39/59 / 61 / 0,491; F8 0,349 / 33/59 / 22 / 0,579; F13U 0,304 / 25/59 / 5 / 0,562; F13 0,390 / 34/59 / 17 / 0,618. Wilcoxon (AMF Dice, düzeltmesiz): F13–M2 p=0,094; F13U–M2 p=0,689; F4K–M2 p=0,054; F13–F13U p=0,012.
- Yorum (keşifsel): F13 vs M2 farkı kat 3 ile anlamlılık eşiğinin altına düştü. Hakem, F1 çöktüğünde F13'ü ayakta tutan bileşen oldu (F13 > F13U, p=0,012).

### 2026-12-01 — Dış F1 kat 4 de çöküyor (gözlem, değişiklik yok)
- F1 (Dataset505) dış kat 4: AMF sözde Dice 25. epokta 0,42, 50. epoktan itibaren 0,0 (209. epokta hâlâ 0). Bitince MIL'siz koşularda çöküş 17'de 7 olacak; F4 (MIL) 13/13 kararlı. Kat 4'te kat 3'e benzer biçimde uzlaşı yolunun boş kalması beklenir. Donmuş tarif aynen uygulanır.

### 2026-12-01 23:50 — F14 ön kaydı (F14'e ait hiçbir sonuç görülmeden yazıldı; kullanıcı onayı: "Evet, ön kayda al")
- **Gerekçe:** 5 kat yürütülürken MIL terimsiz eğitimlerin AMF'de çöktüğü görüldü (AMF_nnUNet: 17 koşuda 7; F1 dış kat 3 ve 4 dahil). MIL terimli F4 13/13 kararlı. F13'ün zayıf halkası MIL'siz F1 bileşeni. Seçim gerekçesi doğrulama skoru değil, eğitim kararlılığıdır.
- **Uyarı (açıklık):** F14, F13'ün 5 kat sonuçlarının bir kısmı (kat 0–3) görüldükten sonra tasarlandı. Bu nedenle F14'ün 5 kat sonuçları **geliştirme (keşifsel) sonucu** sayılır; F14 lehine doğrulayıcı kanıt yalnız kilitli testtir. Makalede açıkça yazılacak.
- **Tanım — F14:** F13 tarifinin aynısı; tek fark F1 bileşeni yerine **F5** (Dataset505 bölge tabanlı, `AMF_nnUNet_MIL005`, MIL ağırlığı 0,05; 2026-11-23'ten beri tanımlı, değiştirilmedi). Sabitler F13 ile aynı: füzyon (pk=(F4[1]+F4[2]+F5[0])/2, pa=(F4[1]+F5[1])/2, eşik 0,5), MF kapısı R=48, aday eşiği 0,3, 26-komşuluk, uzlaşı (iki model ≥0,5), RandomForest (500 ağaç, min_samples_leaf=2, balanced, random_state=0, aynı 14 öznitelik), hakem eşiği 0,5, iç bölmeler (kat 0: 5/6; kat k: 7+2(k−1) / 8+2(k−1)), durma kuralı (gerçek uyuşmazlık <5 → yalnız uzlaşı), checkpoint_final, 250 epok.
- **Ablasyonlar:** F14F (F4+F5 füzyonu + kapı), F14U (yalnız uzlaşı), F14. F4K ve M2 F13 hattından alınır.
- **Gerekli eğitimler:** F5 dış katlar 1–4 (kat 0 mevcut) ve iç katlar 5–14 (14 eğitim). Mevcut 5 kat kuyruğu (kat 4, M1, M8) bittikten sonra çalışır.
- **Çöküş kuralı:** Çöken model yeniden eğitilmez. F5 dış katların ≥2'sinde çökerse (checkpoint_final ile değerlendirmede AMF bulunan bileşen 0) F14 terk edilir; F13 birincil kalır.
- **Kilitli test için birincil model seçimi (şimdiden sabit):** 5 kat havuzunda (40 hasta) F14'ün bileşen F1'i ≥ F13'ün VE ortalama AMF Dice'ı ≥ F13'ün ise birincil model F14; aksi halde F13. Kilitli testte birincil model, diğer F modeli ve M1, M2, M8 birer kez değerlendirilir; doğrulayıcı hipotez yalnız birincil model ile M1, M2, M8 karşılaştırmasıdır (Holm). Diğer F modeli ikincil olarak raporlanır.
- **İstatistik:** 2026-11-27 ön kaydıyla aynı (hasta düzeyinde Wilcoxon, bootstrap %95 GA, Holm). F14 vs F13 karşılaştırması 5 katta keşifsel olarak raporlanır.
- **Kat 0 yeniden üretim kontrolü:** F14 hattı betiği F5 yerine F1 klasörleri verildiğinde kat 0'da F13_kat0 sonuçlarını birebir vermeli (betik doğruluğu kontrolü).
- **F14 betik kontrolü (2026-12-02, kat 0):** `kod/38_f14_kat.py 0 --kontrol` (F5 yerine F1) çıktıları F13_kat0, F13UR_kat0 ve F8_kat0 ile hasta başına tüm ölçütlerde birebir aynı (maks fark 0,0). F14 kuyruğu (`kod/39_f14_calistir.sh`) 2026-12-01 23:25'te başlatıldı; 5 kat kuyruğu bitince çalışır.

### 2026-12-02 20:08 — Dış kat 4 sonuçları ve 5 kat havuzu (40 hasta; F13 ve M2 tamam, M1/M8 katlar 1–4 sürüyor)
- Kat 4 iç küme: 77 aday, uzlaşı 15, uyuşmazlık 62 (23 gerçek) → hakem eğitildi. Dış F1 kat 4 çöktüğü için dış uzlaşı boş (F13U 0/16, beklenen).

| Model | AMF Dice | AMF NSD | MF Dice | Bulunan | YP | Bileşen F1 |
|---|---|---|---|---|---|---|
| M2 | 0,329 | 0,501 | 0,673 | 8/16 | 13 | 0,432 |
| F4K | 0,331 | 0,544 | 0,659 | 10/16 | 13 | 0,513 |
| F8 | 0,261 | 0,488 | 0,658 | 7/16 | 4 | 0,519 |
| F13U | 0,000 | 0,000 | 0,658 | 0/16 | 0 | 0,000 |
| F13 | 0,320 | 0,477 | 0,660 | 6/16 | 0 | 0,545 |

- **5 kat havuzu (40 hasta, 75 GT AMF bileşeni):** AMF Dice / bulunan / YP / bileşen F1 — M2 0,282 / 33/75 / 42 / 0,440; F4K 0,375 / 49/75 / 74 / 0,495; F8 0,332 / 40/75 / 26 / 0,567; F13U 0,244 / 25/75 / 5 / 0,476; F13 0,376 / 40/75 / 17 / 0,606. MF Dice tüm modellerde 0,697–0,702.
- Wilcoxon (AMF Dice, hasta düzeyi, düzeltmesiz, keşifsel): F13–M2 p=0,150 (20 iyi/17 kötü); F4K–M2 p=0,058; F8–M2 p=0,645; F13U–M2 p=0,451; F13–F13U p=0,001; F13–F4K p=0,185. Katlar 1–4 (32 hasta): F13–M2 p=0,239.
- Yorum: F13 bileşen F1'de en yüksek (0,606 vs M2 0,440) ve YP'yi M2'ye göre 42→17 düşürüyor; AMF Dice'ta M2'den sayısal olarak yüksek (0,376 vs 0,282) ancak fark anlamlı değil. Hakem, F1 bileşeninin çöktüğü katlarda (3, 4) modeli ayakta tutuyor. Bootstrap GA ve Holm nihai analizde (M1/M8 bitince) yapılacak.

### 2026-12-03 — Elektrik kesintisi 3 (makine 09:40'ta yeniden açıldı)
- Kesinti anında M8 kat 2 eğitimi tamamlanmıştı (checkpoint_final 09:33, epok 250 doğrulandı); nnU-Net'in son doğrulama tahmini (fold_2/validation) yarımda kaldı. checkpoint_latest nnU-Net tarafından silindiği için kuyruk betiği bu koşuyu sıfırdan başlatacaktı; bunun yerine eğitim yeniden yapılmadı, yalnız `nnUNetv2_train 501 3d_fullres 2 -tr AMF_nnUNet -p nnUNetResEncUNetMPlans --val` çalıştırıldı (`kod/40_kesinti_m8k2.sh`, 10:05). Ardından 36 (M1/M8 kat 3–4 ve değerlendirmeler) ve 39 (F14) yeniden başlatıldı. Model ağırlıkları değişmedi; sonuçları etkilemez.
- Tamamlanmış: M1 kat 1–2, M8 kat 1–2 (eğitim). Kalan: M1/M8 kat 3–4.

### 2026-12-03 ~10:30 — F14 ön kaydında değişiklik: kısa F14 (hiçbir F14 sonucu görülmeden; F5 dış kat 1–4 henüz eğitilmedi)
- **Gerekçe:** Tam F14'ün 14 F5 eğitimi (~2,5 gün) takvimi 7 Aralık'a taşıyordu. İç kat eğitimleri yalnız hakemi (RandomForest) eğitmek içindi. F13'te çöküş olmayan katlarda hakemin katkısı ihmal edilebilir düzeydeydi (AMF Dice F13U/F13: kat 1 0,530/0,534; kat 2 0,373/0,371); hakemin etkisi esas olarak MIL'siz F1'in çöktüğü katlarda (3, 4) görüldü. F14'ün amacı da tam olarak bu çöküşü kararlı bileşenle (F5) gidermek. Kullanıcı kararı: makale için gerekli olan yapılsın; tam iç katlı sürüm gerekli görülmedi.
- **Yeni tanım — F14:** F4 + F5 füzyonu (pk=(F4[1]+F4[2]+F5[0])/2, pa=(F4[1]+F5[1])/2, eşik 0,5) + MF kapısı R=48 + aday eşiği 0,3, 26-komşuluk + **uzlaşı** (bileşende iki model de ≥0,5). **Hakem yok**, öğrenilen parametre yok, iç kat eğitimi yok. Ablasyon: F14F (füzyon + kapı). Sabitler F13 ile aynı.
- **Gerekli eğitimler:** F5 dış katlar 1–4 (4 eğitim; kat 0 mevcut). Betikler: `kod/41_f14_kisa.py`, `kod/42_f14_kisa_calistir.sh` (36 bitince başlar). Tam sürüm betiği `kod/39_f14_calistir_tam_iptal.sh` olarak saklandı; 39 artık 42'ye yönlendirme.
- **Değişmeyenler:** Çöküş kuralı (F5 ≥2 dış katta çökerse F14 terk), birincil model kuralı (40 hastada F14 bileşen F1 ≥ F13 VE AMF Dice ≥ F13 → F14; aksi halde F13), kilitli test planı, istatistik, F14 sonuçlarının keşifsel sayılması.
- **Betik kontrolü (kat 0):** `41_f14_kisa.py 0 --kontrol` (F5 yerine F1) çıktıları F13UR_kat0 ve F8_kat0 ile hasta başına tüm ölçütlerde birebir aynı (maks fark 0,0).

### 2026-12-04 11:00 — Karşılaştırma modelleri tamam (40 hasta) ve kısa F14 ara durumu (kat 0–2)
- 5 kat kuyruğu 2026-12-04 00:24'te bitti. Havuz (40 hasta, 75 GT AMF) AMF Dice / bulunan / YP / bileşen F1: M1 0,242 / 31 / 40 / 0,425; M2 0,282 / 33 / 42 / 0,440; M8 0,058 / 7 / 5 / 0,161 (olduğu gibi raporlanır); F13 0,376 / 40 / 17 / 0,606. MF Dice 0,687–0,708.
- Wilcoxon (AMF Dice, düzeltmesiz, keşifsel): F13–M1 p=0,001 (28/7); F13–M2 p=0,150 (20/17); F13–M8 p<0,001 (32/1). Nihai Holm/bootstrap F14 bitince.
- Kısa F14 kat 0–2 (24 hasta; ara bakış, karar yok): F14 0,401 / 26/45 / 11 / 0,634; F14F 0,374 / 29/45 / 22 / 0,604; F13 aynı katlarda 0,425 / 28/45 / 10 / 0,675. F5 kat 3 eğitimi epok ~129'da AMF sözde Dice ~0,36 (çöküş yok). Birincil model kuralı yalnız 40 hasta tamamlanınca uygulanır.

### 2026-12-04 23:30 — 5 kat NİHAİ ANALİZ (40 hasta; tam veri) ve birincil model kararı
- Kısa F14 kuyruğu 17:35'te bitti. Betik: `kod/43_nihai_analiz.py`; çıktılar `sonuclar/nihai/` ve `sonuclar/nihai_analiz_cikti.txt`. Eksik olan M1K_kat0 ve M2K_kat0 `37_kapili_kat.py` ile üretildi (ham M1/M2_kat0 dosyaları yeniden yazıldı, yedekle birebir aynı: fark 0,0; yedek `sonuclar/yedek_kat0/`).
- **Özet (40 hasta, 75 GT AMF) — AMF Dice / NSD / bulunan / YP / bileşen F1:** M1 0,242/0,420/31/40/0,425; M2 0,282/0,454/33/42/0,440; M8 0,058/0,100/7/5/0,161; F4K 0,375/0,651/49/74/0,495; F8 0,332/0,597/40/26/0,567; F13U 0,244/0,412/25/5/0,476; **F13 0,376/0,624/40/17/0,606**; F14F 0,372/0,650/45/46/0,542; F14 0,393/0,643/41/29/0,566. MF Dice 0,687–0,708.
- **F5 çöküş kuralı:** her dış katta F5 ≥0,5 olan ve GT ile örtüşen aday bileşen sayısı 9/10/9/8/7 → çöken kat 0; F14 terk edilmedi.
- **Birincil model kuralı:** F14 bileşen F1 0,566 < F13 0,606 (AMF Dice 0,393 ≥ 0,376) → koşulların ikisi birden sağlanmadı → **birincil model F13**. F14 kilitli testte ikincil olarak raporlanır.
- **Ön kayıtlı hipotez (F13 vs referanslar, 40 hasta; Wilcoxon AMF Dice + Holm; bootstrap 10 000, %95 GA):**
  - F13–M1: Dice farkı +0,134 [0,057; 0,209], F1 farkı +0,181 [0,085; 0,276], p_Holm=0,002.
  - F13–M2: Dice farkı +0,095 [0,015; 0,179], F1 farkı +0,166 [0,091; 0,244], Wilcoxon p_Holm=0,150 (anlamlı değil; 20 iyi/17 kötü).
  - F13–M8: Dice farkı +0,319 [0,243; 0,396], F1 farkı +0,445 [0,316; 0,591], p_Holm<0,001.
  - Katlar 1–4 (32 hasta): F13–M1 p_Holm=0,009; F13–M2 p_Holm=0,239 (Dice GA [−0,002; 0,198], F1 GA [0,073; 0,263]); F13–M8 p_Holm<0,001.
- **Keşifsel:** F14–M2 Dice +0,112 [0,039; 0,190], p_Holm=0,024 (25/13); F14–F13 Dice +0,017 [−0,022; 0,064], F1 −0,041 [−0,092; 0,016], p=0,602. Ablasyon: F13–F13U p_Holm=0,003; F13–F8 p_Holm=0,006; F13–F4K Dice farkı yok (p=0,185) ama F1 +0,111 [0,030; 0,186] (YP 74→17).
- **Yorum:** F13, M1 ve M8'den tüm ölçütlerde anlamlı üstün. M2'ye karşı bileşen F1 farkı ve ortalama Dice farkının GA'sı sıfırı dışlıyor, ancak ön kayıtlı Wilcoxon testi anlamlı değil; "M2'den üstün" iddiası 5 katta tam desteklenmiyor. Kural gereği F14'e geçilmedi (F14'ün M2'ye karşı anlamlı sonucu keşifseldir ve veriye bakılarak tasarlanmıştır).
- **Açık nokta:** Kilitli test çıkarım yordamı (5 kat modellerinin topluluğu, F13 hakeminin hangi veriyle eğitileceği) henüz yazılı tanımlı değil; test açılmadan önce ön kayda yazılacak.

### 2026-12-04 23:15 — KİLİTLİ TEST ön kaydı (test açılmadan yazıldı; kullanıcı onayı: "Evet, kaydet ve çalıştır")
- **Küme:** `nnUNet_raw/Dataset501_AMF/imagesTs` + `labelsTs`, 10 hasta. Bugüne kadar hiçbir model seçimi, eşik veya ayar için kullanılmadı. Bir kez çalıştırılır; sonuca göre hiçbir model, eşik veya kural değiştirilmez, yeni geliştirme döngüsü başlatılmaz.
- **Modeller (yeniden eğitim yok):** 5 dış kat modelinin topluluğu (nnUNetv2_predict `-f 0 1 2 3 4`, checkpoint_final, softmax ortalaması; nnU-Net varsayılan çıkarım ayarları). M1 (501 2d AMF_nnUNet), M2 (501 3d_fullres AMF_nnUNet), M8 (501 3d_fullres AMF_nnUNet ResEncM), F4 (501 AMF_nnUNet_MIL005), F1 (505 AMF_nnUNet), F5 (505 AMF_nnUNet_MIL005). F4, F1, F5 olasılıklı kaydedilir.
- **F13 (birincil):** donmuş tarif (füzyon, MF kapısı R=48, aday eşiği 0,3, uzlaşı, 14 öznitelik), F4 ve F1 topluluk olasılıklarıyla. Hakem: aynı ayarlarla (RF 500 ağaç, min_samples_leaf=2, balanced, random_state=0) **40 geliştirme hastasının kat-dışı uyuşmazlık bileşenleriyle** (F13_kat{0..4} doğrulama bileşen tabloları; kat 0 için F13R_kat0) bir kez eğitilir; eşik 0,5. Test bileşenleri yalnız tahmin edilir.
- **F14 (ikincil):** F4 + F5 topluluk olasılıklarıyla füzyon + kapı + uzlaşı; öğrenilen parametre yok.
- **Referanslar:** M1, M2, M8 ham çıktı (birincil karşılaştırma); MF kapılı sürümleri (K) ek olarak.
- **Ölçütler:** 5 kat ile aynı (`05_degerlendir.py`; GT labelsTs). Birincil: hasta başına AMF Dice ve havuzlanmış bileşen F1.
- **Doğrulayıcı hipotez:** F13 vs M1, M2, M8 — hasta düzeyinde Wilcoxon (AMF Dice) + Holm; hasta düzeyinde bootstrap %95 GA (10 000; Dice ve F1 farkı). F14 ve ablasyonlar (F13U, F8) ikincil/keşifsel. n=10 nedeniyle güç düşüktür; anlamsız sonuç "fark yok" kanıtı sayılmaz.
- **Betikler:** `kod/44_kilitli_test.sh` (tahminler), `kod/45_kilitli_test_hat.py` (F13/F14 hattı, değerlendirme, istatistik). Çıktılar `D:/amf_deneyler/kilitli_test/` ve `sonuclar/kilitli_test/`. Değerlendirme için test görüntü/etiketlerinin kopyaları `D:/amf_deneyler/kilitli_test/raw/Dataset501_AMF/{imagesTr,labelsTr}` altına alınır (kaynak dosyalara dokunulmaz).

### 2026-12-05 10:40 — KİLİTLİ TEST SONUÇLARI (10 hasta, 20 GT AMF bileşeni; tek çalıştırma, ön kayda göre; sonuçtan sonra hiçbir şey değiştirilmedi)
- Tahminler 2026-12-04 23:18 – 2026-12-05 05:40 (6 model, hepsi rc=0); hat `kod/45_kilitli_test_hat.py` rc=0. Tam çıktı `sonuclar/kilitli_test_cikti.txt`, tablolar `sonuclar/kilitli_test/`.
- Hakem eğitimi: 136 aday, uyuşmazlık 106 (26 gerçek). Tabloda 39 hasta var: hasta_033'te (1 GT) kat-dışı hiç aday bileşen oluşmamıştı (hasta_033 F13_kat sonucunda bulunan 0, YP 0), bu yüzden satırı yok; sızıntı değil. Eğitim ve test hasta kümeleri kesişmiyor (betikte denetlendi).
- **Özet — AMF Dice / NSD / bulunan / YP / bileşen F1:** M1 0,226/0,440/8/0/0,571; M2 0,343/0,573/9/10/0,462; M8 0,000/0,000/0/0/0,000; M2K 0,357/0,597/9/2/0,581; F13F 0,314/0,562/9/1/0,600; F13U 0,264/0,410/5/0/0,400; **F13 0,384/0,627/9/0/0,621**; F14F 0,350/0,588/9/8/0,486; F14 0,380/0,606/9/7/0,500. MF Dice tüm modellerde 0,688–0,696.
- **Doğrulayıcı hipotez (F13 vs referanslar; Wilcoxon AMF Dice + Holm; bootstrap 10 000 %95 GA):**
  - F13–M1: Dice +0,158 [0,043; 0,281], F1 +0,049 [0,000; 0,176], 7 iyi/1 kötü, p_Holm=0,039.
  - F13–M2: Dice +0,042 [0,012; 0,078], F1 +0,159 [0,025; 0,340], 8 iyi/0 kötü (2 eşit), p_Holm=0,023.
  - F13–M8: Dice +0,384 [0,243; 0,512], F1 +0,621 [0,400; 0,818], 8 iyi/0 kötü, p_Holm=0,023.
  - Üç karşılaştırma da Holm sonrası α=0,05'te anlamlı.
- **İkincil/keşifsel:** F14–M1 p_Holm=0,039, F14–M2 p_Holm=0,023 (Dice +0,037), F14–M8 p_Holm=0,023; F14–F13 Dice −0,005 [−0,044; 0,022], F1 −0,121 [−0,269; −0,022], p=0,383. Ablasyon: F13–F13U Dice +0,12, p_Holm=0,250 (3/0, 7 eşit); F13–F13F Dice +0,070 [0,033; 0,118], p_Holm=0,016.
- **Sınırlar ve yorum:** n=10 ve 20 GT bileşeni; tüm modeller (M8 hariç) 8–9/20 bileşen buluyor, duyarlılık ~%45; 3'er GT bileşenli iki hastada (hasta_002, hasta_047) hiçbir model AMF bulamadı. F13'ün M2'ye üstünlüğü tutarlı ama Dice'ta küçük (+0,042); asıl fark YP'de (10→0). M1'e karşı F1 GA alt sınırı 0 (M1'in de YP'si 0). Sonuçlar 5 kat bulgularıyla aynı yönde; F13'ün M2'ye karşı ön kayıtlı Wilcoxon testi 5 katta anlamlı değil (p_Holm=0,150), kilitli testte anlamlı. Kilitli test kapanmıştır; yeni geliştirme döngüsü yapılmayacak.

### 2026-12-05 19:42 — Kilitli test DUYARLILIK analizi ön tanımı (hakem 2. tur MAJ-3; kullanıcı onayı: "Evet, çalıştır"; sonuçlar görülmeden yazıldı)
- **Amaç:** Kilitli testteki topluluklarda eğitimde çökmüş kat modellerinin etkisini ölçmek. Ana (önceden belirlenmiş) kilitli test sonucu değişmez; bu analiz **post hoc duyarlılık analizi** olarak raporlanır, hiçbir model/eşik/kural değiştirilmez.
- **Çöküş tanımı:** Tablo 5 ile aynı (son 25 epokta AMF sözde Dice ortalaması < 0,01; `sonuclar/makale/egitim_kararliligi.csv`). M2: dış kat 1 çökmüş; ağ B (F1): dış kat 3 ve 4 çökmüş.
- **M2-4:** M2 (501, 3d_fullres, AMF_nnUNet, checkpoint_final) kat 0, 2, 3, 4 topluluğu; ham çıktı ve MF kapılı (M2-4-G).
- **F13-B3:** F13 hattı aynen (füzyon, MF kapısı R=48, aday 0,3, uzlaşı, kilitli testteki aynı RF hakemi: 40 hastanın kat-dışı uyuşmazlık bileşenleri, random_state=0), yalnız ağ B olasılıkları kat 0, 1, 2 topluluğundan (çökmemiş üyeler). Ağ A değişmez (5 kat).
- **Karşılaştırmalar (hepsi post hoc, düzeltmesiz p + hasta düzeyinde bootstrap %95 GA, 10 000, rng 0):** F13 vs M2-4; F13 vs M2-4-G; F13-B3 vs M2-4; F13-B3 vs F13 (betimsel). Sonuç ne olursa olsun makaledeki önceden belirlenmiş sonuç olduğu gibi kalır; bu analiz yalnız ek bilgi olarak ve sonucu ne olursa olsun raporlanır.
- **Çalıştırma:** `kod/57_duyarlilik_tahmin.sh` (tahmin), `kod/58_duyarlilik_analiz.py` (hat, değerlendirme, istatistik). GPU başka bir projeyle paylaşılarak çalıştırıldı (kullanıcı kararı); bu sonucu etkilemez.

### 2026-12-06 01:10 — Kilitli test DUYARLILIK analizi SONUÇLARI (post hoc; ön tanım 2026-12-05 19:42)
- Tahminler 00:31'de bitti (rc=0); `58_duyarlilik_analiz.py` rc=0. Çıktı: `sonuclar/makale/duyarlilik/` (ozet.csv, karsilastirmalar.csv, F13B3_bilesenler.csv), `sonuclar/makale/duyarlilik_cikti.txt`.
- Özet (AMF Dice / bulunan / YP / bileşen F1): F13 0,384 / 9/20 / 0 / 0,621; F13-B3 0,393 / 9/20 / 2 / 0,581; M2 0,343 / 9 / 10 / 0,462; M2-4 0,352 / 9 / 11 / 0,450; M2-4-G 0,373 / 9 / 3 / 0,562.
- Karşılaştırmalar (düzeltmesiz): F13 vs M2-4 ΔDice +0,032 [−0,002; 0,091], p=0,312 (anlamlı DEĞİL; ΔF1 +0,171 [0,026; 0,366]); F13 vs M2-4-G +0,011, p=1,000; F13-B3 vs M2-4 +0,040 [0,011; 0,086], p=0,016; F13-B3 vs F13 +0,008, p=0,312; M2-4 vs M2 (ön tanımda yoktu, betimsel) +0,010, p=0,250.
- **Aleyhte bulgu:** Ön kayıtlı F13 > M2 Dice üstünlüğünün bir kısmı M2 topluluğundaki çökmüş üyeden kaynaklanıyor; çökmüş üye çıkarılınca fark anlamlı değil. Ön kayıtlı sonuç değiştirilmedi; makaleye §3.4, Tartışma, Sınırlılıklar, Sonuç, Özet ve Tablo S11 olarak eklendi.

### 2026-12-06 — 3. hakem turu (AI hakem) ek analizleri (post hoc, yeni çıkarım yok)
- `kod/59_hakem3_ek_analizler.py`: bire bir eşleştirmeli bileşen F1 = 2D/(G+N) ve hasta düzeyinde kümelenmiş bootstrap GA (10 000, rng 0). Çıktı `sonuclar/makale/hakem3_ek/`. Yöntem tanımındaki eksik eşitlik koşulu düzeltildi; sıralama değişmedi. Ayrıntı: `makale/hakem3/01_degerlendirme_ve_degisiklikler.md`.

## 2026-12-06 — Makale sunumu: F14 → "MIL-B" (ablasyon olarak yeniden çerçeveleme)
- Yalnız sunum değişikliği; hiçbir sonuç, model, eşik veya analiz değişmedi. Önceden kayıtlı ikincil model F14, makalede
  "önceden kaydedilmiş alternatif yapılandırma MIL-B" adıyla ablasyon satırı olarak raporlanır (Tablo 4a/6b; Tablo 2/6a'dan çıkarıldı).
- Seçim kuralı, önceden kayıt ve sapma (f) korunur; F14'ün referans yöntemlerle keşifsel karşılaştırmaları Ek Tablo S12'ye taşındı.
- Eski 3.5 bölümü 3.2'ye paragraf olarak taşındı; 3.6 → 3.5. Fig. 4 lejantı "(MIL-B)". Yedek: makale/manuscript_draft_v7_F14_oncesi.md.

## 2026-12-06 — Makale sunumu: F13 → "Proposed" / "the proposed framework"
- Yalnız ad değişikliği; sonuç değişmedi. Tablolarda "Proposed", metinde "the proposed framework"; F13-B3 → "Proposed-B3".
- F13 kodu yalnız keşif aşaması bağlamında korunur (Ek Tablo S1 satırı "F13 (proposed)", F1–F13, F6–F13, "final candidate (F13; hereafter the proposed framework)").
- Fig. 3, 5, 6 etiketleri "Proposed" olarak yeniden üretildi (eski sürümler makale/sekiller/yedek_F13_etiketli/). Yedek: makale/manuscript_draft_v8_F13_oncesi.md.

## 2026-12-06 — Dil: "the proposed framework" tekrarları azaltıldı
- Her bölümde ve her şekil/tablo altyazısında ilk geçiş korunur, sonrakiler "the framework" (87 → 23). Yedek: makale/manuscript_draft_v9_tekrar_oncesi.md.

## 2026-12-06 — Şekiller: Fig. 1 yeniden çizildi (61_fig1_sema_v2.py; a: anatomi, b: MF kapısı; altyazı güncellendi; eski: makale/sekiller/yedek_fig1/). Fig. 2 ok düzeltmesi: adaylar ayrı A ve B olasılıklarından (max) türetildiği için A/B ortak hattı aday paneline bağlandı; füzyon -> aday oku "gate" olarak etiketlendi.

## 2026-12-06 — Dil düzeltmesi (proofreading)
- 4 bölüm ajanından 101 düzeltme önerisi; her biri sayı ve atıf köşeli parantezleri birebir korunarak uygulandı. Amerikan yazımına geçildi (labeled, center, behavior vb.); tablolarda eksi işareti U+2212 yapıldı.
- İçerik düzeltmeleri: Fisher testi 8/15 vs 0/5 tek yönlü p = 0,051 yerine diğerleriyle tutarlı iki yönlü p = 0,055 (scipy fisher_exact ile yeniden hesaplandı); "consistent with 0.42" -> "close to 0.42"; "the only AI study" -> "that we identified"; Ek giriş cümlesi S11/S12 durumuna göre düzeltildi. Yedek: makale/manuscript_draft_v10_proofread_oncesi.md.

## 2026-12-06 — Kontrol noktaları düzeltildi: "shows" -> "suggests" (Tartışma); 42/59 ile 40 bulunan arasındaki fark açıklandı (2 GT bileşeni ikişer parçayla örtülü; D_maske_gt_bilesen.csv n_tahmin=2 olan 2 bileşen ile doğrulandı); A-G ilk geçtiği yerde açıldı; "Fisher's exact test".

## 2026-12-06 — Başlık (yazar kararı, Seçenek 1): "Three-dimensional segmentation of the mental and accessory mental foramina in cone-beam computed tomography using an anatomically gated two-network deep learning framework". Hakem 2. tur MAJ-1 karşılandı.

## 2026-12-06 — Gönderim hazırlığı: ana metne başlık sayfası ve Declarations iskeleti (yalnız yer tutucular) eklendi; makale/gonderim_oncesi_kontrol_listesi.md/.docx hazırlandı (dergi henüz belli değil). Yedek: makale/manuscript_draft_v12_beyan_oncesi.md.

## 2026-12-06 — Kod deposu: https://github.com/mturkoglu23/amf-cbct-segmentation (public, MIT). Yalnız kod + README + requirements; veri, maske, ağırlık, sonuç dosyaları yok; klasör adındaki kişi adı yollarda amf_project ile değiştirildi. Yerel kopya: github_repo/. Makale §2.8 ve Declarations güncellendi.

## 2026-12-06 — Bulgular: paragraf başındaki 5 italik başlık (3.1 duyarlılık, 3.4 hata analizi, 3.5 sıkı eşleştirme/bileşen boyutu/görüş alanı) kaldırıldı, konu cümleye işlendi. Kaynak 27 (SMP) tamamlandı: v0.6.0, GitHub 2019, URL gh api ile doğrulandı. Yedek: makale/manuscript_draft_v14_italik_oncesi.md.

## 2026-12-06 — Etiketleme yazılımı: Roboflow (§2.2). Protokol ve değişiklik kaydı GitHub deposuna eklendi (protocol/PROTOKOL.md; kişi adı içeren klasör adı amf_project yapıldı). Makalede veri/kod ayrıntısı yalnız sondaki "Data and code availability" beyanında: kod+protokol açık, veri kabulden sonra talep üzerine aynı depodan. Yedek: makale/manuscript_draft_v15_veri_kod_oncesi.md.

## 2026-12-06 — Özet ~380 -> 359 sözcük. §2.5.1 son cümlesi: [25] (arXiv:2604.08015) tam metni okunarak orijinal MIL teriminden farklar yazıldı (26- vs 6-bağlantılılık, λ 0,05 vs 0,2, CAT/Tversky terimi yok; yama düzeyi ve yalnız tam çözünürlük ortak), amf_trainers.py ile doğrulandı. §2.8 CLAIM yer tutucusu metinden çıkarıldı (kontrol listesinde). Şekil ve tablo altyazıları yalnız başlığa indirildi. Yedek: makale/manuscript_draft_v16_baslik_oncesi.md.

## 2026-12-06 — Şekil/tablo sırası: ek tablolar ilk atıf sırasına göre S1–S14 olarak yeniden numaralandı (eski S4->S3, S3b->S4, S3c->S5, S5->S6, S6->S7, S7->S8, S12->S9, S11->S10, S8->S11, S3a->S12, S9->S13, S10->S14) ve ek dosyada bu sıraya dizildi; S3b (yeni S4) için §3.1e atıf eklendi; §2.1deki erken "Figs. 2 and 6" ve §3.2deki erken "Table 6b" atıfları kaldırıldı. Ana şekil/tablolar ve ekler artık ilk atıf sırasında. Yedek: makale/manuscript_draft_v17_sira_oncesi.md.

## 2026-12-06 — Word yerleşimi: aynı paragrafta atıf yapılan şekil/tablo, atıf sırasına göre yerleştirilir (51_word_cikti.py). Fig. 3 ve Fig. 5 için metne kısa yorum cümleleri eklendi (değerler Tablo 3 ve Tablo 6a ile aynı).

## 2026-12-21 — Hekim düzenlemeleri ana metne aktarıldı (başlık sayfası, giriş 1. paragraf ve kaynak 3, §2.1 kurum/etik/cihaz/ölçütler, §2.2 etiketleme, Tablo 1 yaş-cinsiyet-cihaz, 4. sınırlılık, etik beyanı). Veri dışa aktarma denetimi (tam veri, 50 hasta, 33.352 kesit, salt okuma): JPEG kalite faktörü 100 (nicemleme tablolarından), EXIF/yazılım bilgisi yok, kesit indeksleri ardışık, maske eşleşmesi tam, ardışık özdeş kesit yok, komşu kesit korelasyonu medyanı 0,994–0,998; 8 kübik olmayan hacim = 8 geniş FOV hastası. Çıktı: sonuclar/veri_disa_aktarma/kesit_denetimi.csv. Not: 18 hacimde tek kesitlik 5–10 gri düzeyi ortalama parlaklık sıçraması görüldü (nedeni belirlenemedi; sıralama hatası bulgusu yok). Ayrıca kesit sayısı metinde 667–672 yazıyordu, doğrusu 666–669 (düzeltildi). Hekime yaş/cinsiyet formu: makale/hekim_icin_hasta_gruplari.xlsx. Yedek: makale/manuscript_draft_v18_hekim2_oncesi.md.

## 2026-12-21 — Etiketleme yazılımı Roboflow (yazar teyidi; hekim metnindeki "Annota" düzeltildi). Kalan tüm boşluklar Türkçe açıklamalı [EKSİK: ...] notlarına çevrildi; Word çıktısında sarı. Yedek: makale/manuscript_draft_v19_turkce_not_oncesi.md.

## 2026-12-21 — 4. hakem turu (3 ajan): hakem raporu makale/hakem4/01, ayıklama 02 (7 gerekli / 10 gereksiz), uygulama 03. Uygulananlar: R1 M2-G testinde bootstrap GA/Wilcoxon çelişkisi ifadeleri; R2 "pre-registered" -> "pre-specified"; R3 çöküş katkısı 250 epok/tek tohum koşuluna bağlandı; R4 (daraltılmış, post hoc) <10 voksel 8 referans bileşen dışlanınca CV bileşen F1: önerilen 0,645, M2 0,465, M2-G 0,525 (63_kucuk_bilesen_duyarlilik.py); R5 fiziksel ölçek yalnız varsayım olarak (0,20–0,24 mm/voksel); R6 Fig. 6 YP sayısı hemimandibula bazında (62_gorsel_sonuclar_v2.py; Vaka 1: 1+5=6, metinle uyumlu); R7 özet ve §3.4 ifade düzeltmeleri. Tablo satırları ve önceki sayılar değişmedi (denetlendi). Yedek: makale/manuscript_draft_v20_hakem4_oncesi.md.

## 2026-12-22 — Son kontrol (3 denetim ajanı + 1 düzeltme ajanı): makale/hakem4/son_kontrol_A/B/C.md ve son_kontrol_uygulanan.md. Hakeme cevap tarzı ifade yok; mantık/tutarlılık düzeltmeleri (kilitli test "önceden tanımlı değerlendirme bir kez", §2.7 post hoc listesi tamamlandı, λ=0,2 ifadesi Tablo S1 ile uyumlu, YP aralığı, M1 çökmüş üye, Tablo 5 yalnız ÇD koşuları, hakem kazancının çoğunun B çöktüğü katlardan geldiği, iddia 3B nnU-Net ile sınırlandı, aday kodları F1–F13 -> C1–C13). Sonuç sayıları değişmedi; tablo verisi yalnız "−0.000"->"0.000" ve aday kod etiketleri. Veri beyanı kullanıcı ifadesine döndürüldü (kabulden sonra depodan talep üzerine). Yedek: makale/manuscript_draft_v21_son_kontrol_oncesi.md.

## 2026-12-22 — Son dil düzeltmesi (scientific-manuscript-writing M5): 4 ajandan 40 öneri, sayı/atıf denetimiyle uygulandı; kalan İngiliz yazımları (neighbourhood vb.) Amerikan yazımına, "vs" -> "vs." birleştirildi; HD95 ilk kullanımda açıldı. Yedek: makale/manuscript_draft_v22_proofread2_oncesi.md.

## 2026-12-22 — Yapı düzenlemesi (kullanıcı isteği): alt başlıklar tablo/şekil cümlesiyle başlamıyor; giriş sonunda çalışma paragrafı + "The main contributions of this paper are as follows:" madde listesi; her ana tablo/şekil için giriş paragrafı + "As shown in…" yorumu; §2.5 şekil altında 9 adımlı işlem listesi. Yeni Fig. 2 (veri kümesine genel bakış; 64_veri_kumesi_sekli.py: örnek kesitler, 3B görünüm, bileşen hacmi dağılımı, hasta başına bileşen sayısı); eski Fig. 2–6 -> Fig. 3–7. Sayılar ve tablo satırları değişmedi. Yedekler: makale/manuscript_draft_v23_yapi_oncesi.md, v24_fig_oncesi.md.

## 2026-12-22 — Denklem ve son mantık kontrolü: 3 denklem ve satır içi formüller kodla (35_f13_kat.py, amf_trainers.py) birebir uyumlu; F1 formülleri cebirsel olarak doğrulandı. Word dönüştürmede satır içi biçim tutarlılığı düzeltildi (A/B üst simgesi dik, F1 ve D italik). Yeniden yapılandırılan metinde düzeltmeler (son_kontrol_D_uygulanan.md): Tablo 4b atıfları, işlem listesinde füzyon/aday ayrımı, Tablo 1 atfı, Fig. 6 + Tablo 6a, AMF önceliği (kodla doğrulandı), mekanik alt bölüm açılışları. Gönderim şekilleri: makale/gonderim_sekilleri/Fig1–Fig7.

## 2026-12-22 — Sarı notlar ([EKSİK]) hekime hitaben samimi Türkçe ile yeniden yazıldı ("[Hocam, …]"); Word çıktısında sarı vurgulu. Yedek: makale/manuscript_draft_v26_not_oncesi.md.

## 2026-12-22 — Hekim, dışa aktarma ayrıntılarına hakim olmadığını belirttiği için §2.1 notu dürüst ifadeyle kapatıldı: yazılım/ayarlar belgelenmemiş, görüntülerde meta veri yok; kalite ve yığın bütünlüğü doğrudan görüntülerden doğrulandı. Tablo 1 yaş/cinsiyet notları Excel formuna (hekim_icin_hasta_gruplari.xlsx) yönlendirildi. Yedek: makale/manuscript_draft_v27_hekim_notu_oncesi.md.

## 2026-12-22 — Kullanıcı kararı: dışa aktarma ayarlarına ilişkin cümle, onam notu/satırı ve 8 hastanın FOV sorusu metinden çıkarıldı; Tablo 1 yaş/cinsiyet yalnız toplam (geliştirme/test "—"). Etik onay §2.1 ve Declarations içinde. Yedek: makale/manuscript_draft_v28_sade_oncesi.md.
## 2026-12-26 — Hocanın güncel Word sürümü işlendi: §2.1 dekanlık izni, anonimleştirme (kısaltılmış) ve Helsinki cümleleri; Funding ve Competing interests dolduruldu; boş Acknowledgements satırı silindi. Yedek: makale/manuscript_draft_v30_hoca_guncel_oncesi.md.
## 2026-12-26 — Kaynakça doğrulaması (34 kaynak, Crossref/PubMed/arXiv): uydurma veya geri çekilmiş kaynak yok. [24] IEEE ISBI 2026'da hakemli yayımlanmış -> künye ve 'yalnız [23] hakemli' cümlesi düzeltildi; [20] başlığı düzeltildi; [20] Tartışma cümlesi (MLF 'larger' değil) ve [21], [34], [7], [11] atıf-iddia ifadeleri inceltildi ('about 1 mm' için [4,10] eklendi); [25] 'size-adaptive' -> 'component-adaptive Tversky'; Vancouver ilk 6 yazar + et al. birleştirildi; LNCS kayıtlarına bildiri kitabı adları; [27] yıl 2026; [34] sayı (8). Ek Tablo S4'te köşeli parantezli sıfır sayıları '; n' biçimine alındı. Yedek: makale/manuscript_draft_v31_kaynakca_oncesi.md.
## 2026-12-26 — Üçüncü dil düzeltmesi (academic-english-editor, 4 ajan): 30 dil düzeltmesi uygulandı (sayı denetimi: yalnız aşağıdaki eklenen değerler). Ek Tablo S4'te boş kalan A-G kilitli test hücreleri, Tablo 6a ile aynı kaynaktan (sonuclar/makale/hakem_ek/D_maske_hasta_A.csv) dolduruldu: Dice medyan 0.369 (0.326–0.471), sıfır 2; NSD 0.594 ± 0.341 (post hoc). 'tied pairs' -> 'zero differences'; 'unbiased candidates' -> 'out-of-sample candidates'; Tablo S1 'anatomical gate' -> 'MF gate'. Yedek: makale/manuscript_draft_v32_proofread3_oncesi.md.
## 2026-12-27 — Ek dosya sadeleştirildi (kullanıcı kararı: yalnız gerekli tablolar; hakem isterse eklenecek): 14 tablodan 6'ya. Kalan: keşif aşaması (S1), kat bazında sonuçlar (S2, eski S3), bootstrap GA (S3, eski S5), çöken kat dışı CV (S4, eski S6), çöken modelsiz kilitli test (S5, eski S10), bileşen boyutu (S6, eski S13). Çıkarılan: eski S2, S4, S7, S8, S9, S11, S12, S14; ana metindeki sayılar korundu, ek mimariler için tek cümlelik özet eklendi (fold 0 AMF Dice 0.217–0.228 vs. 0.289; F1 0.292–0.457 vs. 0.514, eski S2'den). Yedek: makale/manuscript_draft_v33_ek_sadelestirme_oncesi.md.
