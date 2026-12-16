# Stroke Detection on Brain CT

[English](#english) · [Türkçe](#türkçe)

## English

A 3-week project that detects stroke on non-contrast brain CT slices, first as
**stroke / no stroke**, then as **ischemic / hemorrhagic**. The goal is a good model whose
score can be trusted, so data leakage is handled before any training.

> Educational research work, not a medical device. Developed with AI support.

### Plan

**Week 1: a trustworthy baseline**
- [x] Day 1: data audit and scan-level split
- [x] Day 2: preprocessing from DICOM (real density in HU) and a lesion table
- [ ] Day 3: non-image baseline and simple image features
- [ ] Day 4: CNN baseline (pretrained ResNet-18), one fold
- [ ] Day 5: 5-fold cross-validation with confidence intervals
- [ ] Day 6: random split vs. scan-level split
- [ ] Day 7: week 1 report

**Week 2: is it really looking at the stroke?**
- [ ] Day 8: image-editing reliability test
- [ ] Day 9: training for reliability
- [ ] Day 10: 5-fold comparison with the baseline
- [ ] Day 11: testing on scanner brands the model has never seen
- [ ] Day 12: which strokes are missed? Size and contrast analysis
- [ ] Day 13: calibration and an "I am not sure" option
- [ ] Day 14: week 2 report

**Week 3: from model to device**
- [ ] Day 15: ischemic vs. hemorrhagic classification
- [ ] Day 16: a second architecture
- [ ] Day 17: repeated seeds and ablation study
- [ ] Day 18: ONNX export and INT8 quantization for embedded use
- [ ] Day 19: one single evaluation on the locked test set
- [ ] Day 20: command-line demo
- [ ] Day 21: model card and final report

### Data

TEKNOFEST-2021 Stroke Data Set, published on the
[Turkish Ministry of Health open data portal](https://acikveri.saglik.gov.tr/Home/DataSetDetail/1)
and labelled by radiologists. Please cite: Koç U. et al., *Artificial Intelligence in Healthcare
Competition (TEKNOFEST-2021): Stroke Data Set*, Eurasian J Med 2022;54(3):248-258,
[doi:10.5152/eurasianjmed.2022.22096](https://doi.org/10.5152/eurasianjmed.2022.22096).

All rights to the images belong to the Ministry. **No CT image is stored in this repository**;
check the portal's terms of use before using the data.
For convenience, the download script takes the files from a third-party GitHub mirror at a fixed
commit (about 1.5 GB).

### Run

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/day01_split.py
python scripts/day02_preprocess.py
pytest
```

### Day 1: data audit and scan-level split

| Class | Slices |
|-------|-------:|
| Normal (includes chronic ischemic findings) | 4,427 |
| Ischemia | 1,130 |
| Bleeding | 1,093 |
| **Total** | **6,650** |

![Scan-level split](figures/day01_split.png)

**Problem:** slices of one CT scan look alike. If some are used for training and others for
testing, the model can score well by remembering. In an ordinary random split, **99%** of the
slices belong to a scan that is spread over several folds.

**Solution:** the data has no patient IDs, but each DICOM file keeps a technical number that the
scanner builds from its device, time and counter. Slices that share it are put in one group:
**655 groups**, with a median of 10 slices. A group never crosses folds. The identifiers
themselves are not stored here, only an anonymous group number.

**Check:** 98% of the look-alike pairs (thumbnail correlation above 0.95) were already in the same
group, although the grouping never looks at the images at that step. No group mixes two classes.

One seventh of the data is locked as a test set and will be used only once, on Day 19.

**Correction:** the first version of this split, published earlier the same day, used only image
similarity. It still broke up most scans, so it was replaced before any model result was published.

**Limitation:** the groups are scans, not patients. The dataset paper reports 877 CTs of 819
patients, so some patients were scanned more than once, and some groups here hold more than one scan.

### Day 2: real density (HU) and a lesion table

**What:** every DICOM slice is converted to Hounsfield units (HU), the density scale of CT: air is
-1000, water 0, brain about 30-40, fresh blood usually 50-90. Values are clipped to -200..300, the
slice is padded to a square and resized to 256 pixels. Three contrast settings ("windows") will be the
three input channels of the model. The 951 slices of the locked test set were not opened in this step.

**Why:** a normal picture file has already lost the real density. HU also lets us *measure* each
lesion. Its density is compared with a ring around it and with the same place on the other side of the
head; for this, the code finds the line that best folds the head onto itself.

| Median per slice | Ischemia | Bleeding |
|------------------|---------:|---------:|
| Slices (scan groups) | 969 (147) | 937 (141) |
| Lesion area | 10.6 cm² | 4.1 cm² |
| Lesion minus surroundings | -6.0 HU | +20.3 HU |
| Lesion minus opposite side | -5.3 HU | +21.6 HU |
| Difference under 5 HU | 44% of slices | 3% of slices |

![Lesion contrast and size](figures/day02_lesions.png)

**Result:** the numbers agree with medicine: blood is brighter than brain and ischemia is slightly
darker. In 44% of the ischemic slices the difference is under 5 HU, which explains why ischemia is
hard to see on CT.

**A hidden clue in the picture files:** 48 of the PNG files contain a small magenta cube, drawn by the
viewing software to show the orientation. All 48 are stroke slices (9 scan groups) and none is normal.
A model trained on the PNG files could use the cube as a shortcut. We train on the DICOM pixels,
which do not contain it. The cube was also removed from the lesion masks.

**Limitation:** lesion outlines come from the radiologists' overlay pictures, one slice at a time, so
this is an area, not a volume. In 38% of the bleeding slices (5% for ischemia) more than a tenth of
the lesion lies opposite another part of the lesion. There, the opposite side is not healthy tissue,
and Day 8 must handle these slices separately.

---

## Türkçe

Kontrastsız beyin BT kesitlerinde inme tespit eden 3 haftalık bir proje. Önce
**inme var / yok**, sonra **iskemik / hemorajik** ayrımı yapılacak. Amaç, skoruna güvenilebilen
iyi bir model; bu yüzden eğitimden önce veri sızıntısı ele alınıyor.

> Eğitim ve araştırma amaçlıdır, tıbbi cihaz değildir. Yapay zekâ desteğiyle geliştirilmiştir.

### Plan

**1. hafta: güvenilir bir başlangıç modeli**
- [x] 1. gün: veri denetimi ve tarama düzeyinde bölme
- [x] 2. gün: DICOM'dan ön işleme (gerçek yoğunluk, HU) ve lezyon tablosu
- [ ] 3. gün: görüntüsüz başlangıç modeli ve basit görüntü öznitelikleri
- [ ] 4. gün: CNN başlangıç modeli (ön eğitimli ResNet-18), tek kat
- [ ] 5. gün: güven aralıklarıyla 5 katlı çapraz doğrulama
- [ ] 6. gün: rastgele bölme ile tarama düzeyinde bölme karşılaştırması
- [ ] 7. gün: 1. hafta raporu

**2. hafta: model gerçekten inmeye mi bakıyor?**
- [ ] 8. gün: görüntü düzenleyerek güvenilirlik testi
- [ ] 9. gün: güvenilirlik için eğitim
- [ ] 10. gün: başlangıç modeliyle 5 katlı karşılaştırma
- [ ] 11. gün: modelin hiç görmediği cihaz markalarında test
- [ ] 12. gün: hangi inmeler kaçıyor? Boyut ve kontrast analizi
- [ ] 13. gün: kalibrasyon ve "emin değilim" seçeneği
- [ ] 14. gün: 2. hafta raporu

**3. hafta: modelden cihaza**
- [ ] 15. gün: iskemik / hemorajik sınıflandırma
- [ ] 16. gün: ikinci bir mimari
- [ ] 17. gün: farklı tohumlarla tekrar ve bileşen analizi
- [ ] 18. gün: gömülü kullanım için ONNX ve INT8 niceleme
- [ ] 19. gün: kilitli test setinde tek seferlik değerlendirme
- [ ] 20. gün: komut satırı demosu
- [ ] 21. gün: model kartı ve final raporu

### Veri

[Sağlık Bakanlığı Açık Veri Portalı](https://acikveri.saglik.gov.tr/Home/DataSetDetail/1)'nda
yayımlanan, radyologların etiketlediği TEKNOFEST-2021 İnme Veri Seti. Kaynak: Koç U. ve ark., *Artificial Intelligence in Healthcare
Competition (TEKNOFEST-2021): Stroke Data Set*,
Eurasian J Med 2022;54(3):248-258,
[doi:10.5152/eurasianjmed.2022.22096](https://doi.org/10.5152/eurasianjmed.2022.22096).

Görüntülerin tüm hakları Bakanlığa aittir. **Bu depoda hiçbir BT görüntüsü yoktur**; veriyi
kullanmadan önce portalın kullanım koşullarına bakın. Kolaylık için indirme betiği,
dosyaları üçüncü tarafa ait bir GitHub kopyasından sabit bir sürümle alır (yaklaşık 1,5 GB).

### Çalıştırma

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/day01_split.py
python scripts/day02_preprocess.py
pytest
```

### 1. gün: veri denetimi ve tarama düzeyinde bölme

| Sınıf | Kesit |
|-------|------:|
| Normal (kronik iskemik bulgular dahil) | 4.427 |
| İskemi | 1.130 |
| Kanama | 1.093 |
| **Toplam** | **6.650** |

![Tarama düzeyinde bölme](figures/day01_split.png)

**Sorun:** aynı BT taramasının kesitleri birbirine benzer. Bir kısmı eğitimde, bir kısmı testte
olursa model ezberleyerek yüksek skor alabilir. Sıradan bir rastgele bölmede kesitlerin **%99**'u,
birden fazla kata dağılmış bir taramaya ait.

**Çözüm:** veride hasta numarası yok, ama her DICOM dosyası cihazın kendi bilgisi, zaman ve sayaçtan
ürettiği teknik bir numara taşıyor. Bu numarası ortak olan kesitler aynı gruba kondu: **655 grup**,
ortanca 10 kesit. Bir grubun kesitleri asla farklı katlara dağılmaz. Numaraların kendisi burada
saklanmaz, yalnızca anonim bir grup numarası tutulur.

**Kontrol:** çok benzer görüntü çiftlerinin (küçük resim korelasyonu 0,95'in üzerinde) %98'i, o
adımda görüntülere hiç bakılmadığı hâlde zaten aynı gruptaydı. Hiçbir grupta iki sınıf karışmıyor.

Verinin yedide biri test seti olarak kilitlendi; yalnızca 19. günde, tek bir kez kullanılacak.

**Düzeltme:** bu bölmenin aynı gün yayımlanan ilk sürümü yalnızca görüntü benzerliğine dayanıyordu
ve taramaların çoğunu hâlâ bölüyordu. Herhangi bir model sonucu yayımlanmadan önce değiştirildi.

**Sınırlama:** gruplar hasta değil, taramadır. Veri setinin makalesi 819 hastaya ait 877 BT
bildiriyor; yani bazı hastalar birden fazla kez taranmış, buradaki bazı gruplar da birden fazla
tarama içeriyor.

### 2. gün: gerçek yoğunluk (HU) ve lezyon tablosu

**Ne yapıldı:** her DICOM kesiti, BT'nin yoğunluk ölçeği olan Hounsfield birimine (HU) çevrildi: hava
-1000, su 0, beyin yaklaşık 30-40, taze kan genellikle 50-90. Değerler -200 ile 300 arasında
sınırlandı, kesit kareye tamamlandı ve 256 piksele küçültüldü. Üç farklı kontrast ayarı ("pencere"),
modelin üç giriş kanalı olacak. Kilitli test setindeki 951 kesit bu adımda açılmadı.

**Neden:** sıradan bir resim dosyası gerçek yoğunluk bilgisini kaybetmiştir. HU sayesinde her lezyonu
*ölçebiliyoruz*. Lezyonun yoğunluğu hem çevresindeki halkayla hem de başın diğer yarısında aynı yere
denk gelen bölgeyle karşılaştırıldı. Bunun için kod, başı kendi üzerine en iyi katlayan çizgiyi buluyor.

| Kesit başına ortanca | İskemi | Kanama |
|----------------------|-------:|-------:|
| Kesit (tarama grubu) | 969 (147) | 937 (141) |
| Lezyon alanı | 10,6 cm² | 4,1 cm² |
| Lezyon eksi çevresi | -6,0 HU | +20,3 HU |
| Lezyon eksi karşı taraf | -5,3 HU | +21,6 HU |
| Farkın 5 HU'dan az olduğu kesitler | %44 | %3 |

![Lezyon kontrastı ve boyutu](figures/day02_lesions.png)

**Sonuç:** sayılar tıbbi bilgiyle uyumlu: kan beyinden daha parlak, iskemi ise biraz daha koyu. İskemik
kesitlerin %44'ünde fark 5 HU'nun altında; iskeminin BT'de neden zor görüldüğünü bu açıklıyor.

**Resim dosyalarındaki gizli ipucu:** PNG dosyalarının 48'inde, görüntüleme yazılımının yön göstermek
için çizdiği küçük, mor-pembe bir küp var. 48'i de inmeli kesit (9 tarama grubu); normal kesitlerin
hiçbirinde yok. PNG dosyalarıyla eğitilen bir model bu küpü kestirme yol olarak kullanabilir. Biz küpün
bulunmadığı DICOM pikselleriyle eğitiyoruz. Küp, lezyon maskelerinden de çıkarıldı.

**Sınırlama:** lezyon sınırları radyologların işaretlediği resimlerden, kesit kesit alındı; yani bu bir
hacim değil, alan ölçümü. Kanamalı kesitlerin %38'inde (iskemide %5) lezyonun onda birinden fazlası,
karşı tarafta yine lezyona denk geliyor. Bu kesitlerde karşı taraf sağlıklı doku sayılamaz; 8. günde
ayrıca ele alınmaları gerekiyor.
