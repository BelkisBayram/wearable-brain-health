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
- [x] Day 3: non-image baseline and simple image features
- [x] Day 4: CNN baseline (pretrained ResNet-18), one fold
- [x] Day 5: 5-fold cross-validation with confidence intervals
- [x] Day 6: random split vs. scan-level split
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
python scripts/day03_baselines.py
python scripts/day04_cnn.py   # about 15 min on 2 CPU cores
python scripts/day05_crossval.py   # about 85 min on 2 CPU cores
python scripts/day06_random_split.py   # about 70 min on 2 CPU cores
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

### Day 3: can a model guess "stroke" without seeing the image?

**What:** three simple models (random forests, same settings, no tuning) were compared before any
neural network. The first sees **only the scanner settings** in the DICOM header: brand, slice
thickness, pixel size, suggested display window and number format. The second sees 19 simple numbers
measured on the image: head size, brain density and left-right difference. The third sees both.

**Why:** scanner settings say nothing about the patient's brain. If they alone can predict the label,
the data contains a **shortcut**, and a high score does not prove that a model recognises stroke.

| Model | AUC, ischemia | AUC, bleeding | Sensitivity, ischemia | Sensitivity, bleeding |
|-------|--------------:|--------------:|----------------------:|----------------------:|
| Scanner settings only | 0.88 (0.83-0.92) | 0.86 (0.82-0.90) | 46% (36-57) | 39% (28-51) |
| Simple image features | 0.91 (0.89-0.94) | 0.90 (0.87-0.93) | 68% (61-74) | 59% (51-68) |
| Both together | 0.95 (0.93-0.97) | 0.93 (0.91-0.95) | 76% (70-82) | 68% (60-76) |

AUC is 0.5 for guessing and 1 for a perfect model. Each slice is scored by a model that never saw its
scan. The alarm threshold aims at 95% specificity and is chosen on the normal slices of the other
folds; the specificity reached was 93%, 95% and 95%. Brackets: 95% bootstrap intervals, drawing whole
scan groups.

![Baselines without a neural network](figures/day03_baselines.png)

**Result:** the model that never sees the image reaches an AUC of about 0.87. The clearest clue is the
display window: 10% of the slices with window 35/80 show a stroke, but 90% of those with window 40/80.
Brand alone is almost useless (0.54). As a check, the labels were shuffled between scans three times;
the AUC then fell to 0.42-0.50, so the pipeline itself does not leak the answer.

**What it means:** from now on a neural network must be compared with these numbers, not with 0.5.

**Limitation:** this shows that a shortcut *exists*, not that a neural network uses it. Our network will
get HU pixels, not the header, so it could only notice such settings indirectly, for example through
noise or sharpness. That is tested in week 2. Also, stroke slices always contain the lesion, while
normal slices come from any height of the head, so head size is a small clue too (0.67 alone).
Some patients may have scans in two folds.

### Day 4: a first neural network (one fold)

**What:** a ResNet-18 that had already learned ordinary photos (ImageNet) was fine-tuned on the HU
slices: 192 pixels, the three windows as colour channels, random flips, small rotations and zooms,
5 epochs, one seed. It trained on folds 1-4 (3,993 slices, 397 scan groups) and was scored on fold 0
(1,137 slices, 113 groups). 51 scan groups of the training folds were kept aside only to choose the
alarm threshold. Training took 13 minutes on 2 CPU cores. The Day 3 forests are scored on the same
fold 0 slices.

**Why:** this is the model the rest of the project tries to break and improve, so it must first be
compared with the shortcut baselines, not with guessing.

| Fold 0 | AUC, ischemia | AUC, bleeding | Sensitivity at 95% specificity*, ischemia | ... bleeding |
|--------|--------------:|--------------:|---------------:|---------------:|
| ResNet-18 | 0.94 (0.90-0.97) | **0.97** (0.94-0.99) | 64% | **85%** |
| Forest: scanner settings + image features | **0.96** (0.92-0.98) | 0.94 (0.88-0.97) | **76%** | 70% |
| Forest: simple image features | 0.92 (0.87-0.96) | 0.89 (0.82-0.94) | 62% | 57% |
| Forest: scanner settings only | 0.82 (0.71-0.92) | 0.90 (0.81-0.96) | 29% | 49% |

\* Here the threshold is set on the fold 0 normal slices themselves, so that all models raise
exactly 5% false alarms. This is optimistic and only used to compare models fairly.

![ROC curves on fold 0](figures/day04_cnn.png)

**Result:** the network is clearly better for **bleeding** (AUC +0.03 over the best forest, 95%
interval +0.01 to +0.07, scans resampled in pairs). For **ischemia** it is *not* better than the forest
that also sees the scanner settings (-0.02, interval -0.05 to +0.01). Inside groups that share one
display window, where the window cannot be the clue, the network still reaches an AUC of 0.93-0.95,
while the settings-only forest drops to 0.78-0.86.

**Honest threshold:** with the threshold chosen on the 51 set-aside scan groups, the network found 85%
of ischemic and 91% of bleeding slices, but specificity on fold 0 was only 89% (83-93), not the
planned 95%. A threshold copied from other scans does not keep its promise; Day 13 deals with this.

**What it means:** a deep network is not automatically better than a simple model. Bleeding is bright
and easy to see; ischemia is the hard part and the place to improve.

**Limitation:** one fold, one seed and 5 epochs, so the differences are rough. Day 5 repeats this on all
five folds.

### Day 5: the same network on all five folds

**What:** the Day 4 recipe (ResNet-18, 192 pixels, 5 epochs, one seed) was trained five times. Each
time one fold is left out and scored, so every one of the 5,699 development slices (561 scan groups)
gets a score from a model that never saw its scan. As on Day 4, each model keeps 1/8 of its training
scan groups aside only to choose its alarm threshold. Training took 15-17 minutes per fold.

**Why:** one fold of about 110 scans is a small sample; a lucky or unlucky fold can move the result.
Five folds use all the development data and show how much the score moves from fold to fold.

| All 5 folds | AUC, ischemia | AUC, bleeding | Sensitivity at 95% specificity*, ischemia | ... bleeding |
|-------------|--------------:|--------------:|--------------:|--------------:|
| ResNet-18 | 0.94 (0.92-0.96) | **0.97** (0.96-0.98) | 74% (65-82) | **90%** (82-94) |
| Forest: scanner settings + image features | **0.95** (0.93-0.97) | 0.93 (0.91-0.95) | **76%** (68-83) | 66% (54-77) |
| Forest: simple image features | 0.91 (0.89-0.94) | 0.90 (0.87-0.93) | 70% (62-77) | 59% (50-68) |
| Forest: scanner settings only | 0.88 (0.84-0.91) | 0.86 (0.82-0.90) | 55% (35-69) | 44% (28-62) |

\* Each fold's threshold is set on that fold's own normal slices, so that every model raises exactly
5% false alarms there (optimistic, only for a fair comparison). Brackets: 95% bootstrap intervals,
drawing whole scan groups and setting the thresholds again in every draw.

![AUC on five folds](figures/day05_crossval.png)

**Result:** Day 4 holds up on all five folds. The network is better than the best forest for
**bleeding** (AUC +0.04, interval +0.02 to +0.06) but not for **ischemia** (-0.01, interval -0.03 to
+0.01). One fold to the next, the network's AUC moved between 0.93 and 0.97 for ischemia and between
0.95 and 0.99 for bleeding.

**Honest threshold:** with each model's own set-aside scans choosing the threshold, the network found
81% (76-86) of ischemic and 93% (89-96) of bleeding slices, but specificity was 92% (90-94) instead
of 95%, and between 89% and 95% depending on the fold. The chosen thresholds ranged from 0.10 to 0.51:
five models trained the same way give very different probabilities for the same kind of slice.

**Repeat check:** fold 0 was trained again with the Day 4 settings. AUC was 0.96 both times (0.956 and
0.960), but the probabilities were not identical (correlation 0.96): CPU training is not exactly
repeatable, so differences of about 0.01 between two models mean little. Day 17 repeats seeds.

**What it means for the project:** this 5-fold score is the reference for weeks 2 and 3. Bleeding is
solved well; ischemia is where the network has not yet shown that it sees more than a simple model
with scanner settings.

**Limitation:** one seed and 5 epochs. Pooling the scores of five different models into one AUC is
slightly unfair to the network, because its probabilities are not on the same scale in every fold;
the mean of the single-fold AUCs is a little higher (0.94 and 0.98).

### Day 6: what if the slices are split at random?

**What:** the Day 5 network was trained again with exactly the same recipe and on the same 5,699
slices. Only the split changed: the five folds were drawn **slice by slice**, a common shortcut,
without looking at which scan a slice comes from. Now 99.5% of the scored slices
have a neighbouring slice of the same scan in the training data. Every slice then has two scores,
one from each split, so the two are compared on the very same slices. Training took 13-15 minutes
per fold.

**Why:** this is claim 1 of the planned paper. A score is only useful if it predicts how the model
will do on a **new patient**, and a new patient's scan is never in the training data.

| Same slices, 5 folds | AUC, ischemia | AUC, bleeding | Sensitivity at 95% specificity*, ischemia | ... bleeding |
|----------------------|--------------:|--------------:|--------------:|--------------:|
| Random slice split (leaky) | 0.98 (0.97-0.99) | 0.99 (0.98-0.99) | 90% (86-94) | 95% (93-97) |
| Scan-level split (Day 5) | 0.94 (0.92-0.96) | 0.97 (0.96-0.98) | 74% (65-82) | 90% (82-94) |

\* Threshold set on each fold's own normal slices, as on Day 5. Brackets: 95% bootstrap intervals,
drawing whole scan groups.

![Random split vs. scan-level split](figures/day06_random_vs_scan.png)

**Result:** the random split makes the same network look clearly better. For **ischemia** the AUC rises
by 0.04 (95% interval +0.02 to +0.05, scans resampled in pairs) and the sensitivity from 74% to 90%.
For **bleeding** the gain is smaller (AUC +0.01, interval +0.005 to +0.02). With the random split the
network would also beat the best forest on ischemia (0.98 vs. 0.95), which on Day 5 it did not.

**Hidden second effect:** with the random split, the threshold chosen on set-aside slices seemed to keep
its promise (specificity 94%, 93-96, instead of 92%), because those set-aside slices were leaky too. A
leaky split inflates not only the score but also our trust in the threshold.

**What it means:** the inflation is largest exactly where the task is hardest. Ischemia is faint, so a
network that has seen the neighbouring slice of the same scan can recognise the patient instead of the
lesion. Every number in this project is therefore measured with the scan-level split.

**Limitation:** one seed and one random draw of the folds; CPU training is not exactly repeatable
(Day 5), but the ischemia gap of 0.04 is about four times larger than that noise. Groups are scans, not
patients, so even the scan-level split may still be slightly optimistic.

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
- [x] 3. gün: görüntüsüz başlangıç modeli ve basit görüntü öznitelikleri
- [x] 4. gün: CNN başlangıç modeli (ön eğitimli ResNet-18), tek kat
- [x] 5. gün: güven aralıklarıyla 5 katlı çapraz doğrulama
- [x] 6. gün: rastgele bölme ile tarama düzeyinde bölme karşılaştırması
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
python scripts/day03_baselines.py
python scripts/day04_cnn.py   # 2 CPU çekirdeğinde yaklaşık 15 dk
python scripts/day05_crossval.py   # 2 CPU çekirdeğinde yaklaşık 85 dk
python scripts/day06_random_split.py   # 2 CPU çekirdeğinde yaklaşık 70 dk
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

### 3. gün: model, görüntüyü görmeden "inme" diyebilir mi?

**Ne yapıldı:** sinir ağına geçmeden önce üç basit model (rastgele orman, hepsi aynı ayarlarla, ince ayar
yok) karşılaştırıldı. Birincisi **yalnızca cihaz ayarlarını** görüyor; bunlar DICOM başlığında yazan marka,
kesit kalınlığı, piksel boyutu, önerilen görüntüleme penceresi ve sayı biçimi. İkincisi görüntüden
ölçülen 19 basit sayıyı görüyor: baş boyutu, beyin yoğunluğu ve sağ-sol farkı. Üçüncüsü ikisini birden görüyor.

**Neden:** cihaz ayarları hastanın beyni hakkında bir şey söylemez. Etiket yalnızca bunlarla tahmin
edilebiliyorsa veride bir **kestirme yol** var demektir; o zaman yüksek skor, modelin inmeyi tanıdığını
kanıtlamaz.

| Model | AUC, iskemi | AUC, kanama | Duyarlılık, iskemi | Duyarlılık, kanama |
|-------|------------:|------------:|-------------------:|-------------------:|
| Yalnızca cihaz ayarları | 0,88 (0,83-0,92) | 0,86 (0,82-0,90) | %46 (36-57) | %39 (28-51) |
| Basit görüntü öznitelikleri | 0,91 (0,89-0,94) | 0,90 (0,87-0,93) | %68 (61-74) | %59 (51-68) |
| İkisi birlikte | 0,95 (0,93-0,97) | 0,93 (0,91-0,95) | %76 (70-82) | %68 (60-76) |

AUC, rastgele tahminde 0,5, kusursuz modelde 1'dir. Her kesiti, o taramayı hiç görmemiş bir model
puanladı. Alarm eşiği %95 özgüllüğü hedefliyor ve diğer katların normal kesitlerinden seçiliyor; ulaşılan
özgüllük sırasıyla %93, %95 ve %95 oldu. Parantez içi: tarama gruplarını bütün olarak çeken %95 bootstrap
aralıkları.

![Sinir ağı olmadan başlangıç modelleri](figures/day03_baselines.png)

**Sonuç:** görüntüyü hiç görmeyen model yaklaşık 0,87 AUC'ye ulaşıyor. En belirgin ipucu görüntüleme
penceresi: penceresi 35/80 olan kesitlerin %10'unda, 40/80 olanların ise %90'ında inme var. Marka tek
başına neredeyse işe yaramıyor (0,54). Kontrol için etiketler taramalar arasında üç kez karıştırıldı; AUC
0,42-0,50'ye düştü, yani yöntemin kendisi cevabı sızdırmıyor.

**Anlamı:** bundan sonra sinir ağını 0,5 ile değil, bu sayılarla karşılaştırmak gerekiyor.

**Sınırlama:** bu sonuç kestirme yolun *var olduğunu* gösterir, sinir ağının onu kullandığını göstermez.
Ağımız başlığı değil HU piksellerini görecek; bu ayarları ancak dolaylı olarak, örneğin gürültü veya
keskinlik üzerinden fark edebilir. Bunu 2. haftada test edeceğiz. Ayrıca inmeli kesitler her zaman
lezyonu içerirken normal kesitler başın her yüksekliğinden geliyor; bu yüzden baş boyutu da küçük bir ipucu
(tek başına 0,67). Bazı hastaların taramaları iki ayrı katta olabilir.

### 4. gün: ilk sinir ağı (tek kat)

**Ne yapıldı:** sıradan fotoğrafları (ImageNet) önceden öğrenmiş bir ResNet-18, HU kesitleriyle ince ayar
eğitiminden geçirildi: 192 piksel, renk kanalları olarak üç pencere, rastgele çevirme, küçük döndürme ve
yakınlaştırma, 5 tur (epoch), tek tohum. 1-4. katlarla (3.993 kesit, 397 tarama grubu) eğitildi ve 0. katta
(1.137 kesit, 113 grup) puanlandı. Eğitim katlarından 51 tarama grubu yalnızca alarm eşiğini seçmek için
ayrıldı. Eğitim 2 CPU çekirdeğinde 13 dakika sürdü. 3. günün ormanları da aynı 0. kat kesitlerinde puanlandı.

**Neden:** projenin geri kalanında bozmaya ve iyileştirmeye çalışacağımız model bu. Önce rastgele tahminle
değil, kestirme yol kullanan başlangıç modelleriyle karşılaştırılması gerekiyor.

| 0. kat | AUC, iskemi | AUC, kanama | %95 özgüllükte duyarlılık*, iskemi | ... kanama |
|--------|------------:|------------:|---------------:|---------------:|
| ResNet-18 | 0,94 (0,90-0,97) | **0,97** (0,94-0,99) | %64 | **%85** |
| Orman: cihaz ayarları + görüntü öznitelikleri | **0,96** (0,92-0,98) | 0,94 (0,88-0,97) | **%76** | %70 |
| Orman: basit görüntü öznitelikleri | 0,92 (0,87-0,96) | 0,89 (0,82-0,94) | %62 | %57 |
| Orman: yalnızca cihaz ayarları | 0,82 (0,71-0,92) | 0,90 (0,81-0,96) | %29 | %49 |

\* Burada eşik, bütün modeller tam olarak %5 yanlış alarm versin diye 0. katın normal kesitlerinin
kendisinde belirlendi. Bu iyimser bir yöntemdir; yalnızca modelleri adil karşılaştırmak için kullanıldı.

![0. katta ROC eğrileri](figures/day04_cnn.png)

**Sonuç:** sinir ağı **kanamada** açıkça daha iyi (en iyi ormana göre AUC +0,03; taramalar eşli
yeniden örneklenerek %95 aralık +0,01 ile +0,07). **İskemide** ise cihaz ayarlarını da gören ormandan
*daha iyi değil* (-0,02; aralık -0,05 ile +0,01). Aynı görüntüleme penceresini paylaşan, yani pencerenin
ipucu olamayacağı gruplarda ağın AUC'si yine 0,93-0,95; yalnızca ayarları gören orman ise 0,78-0,86'ya düşüyor.

**Dürüst eşik:** eşik, ayrılan 51 tarama grubunda seçildiğinde ağ iskemik kesitlerin %85'ini, kanamalıların
%91'ini buldu; ama 0. kattaki özgüllük planlanan %95 değil, yalnızca %89 (83-93) oldu. Başka taramalardan
alınan bir eşik sözünü tutmuyor; bu konu 13. günde ele alınacak.

**Anlamı:** derin bir ağ kendiliğinden basit bir modelden daha iyi olmuyor. Kanama parlak ve kolay
görülüyor; zor olan ve iyileştirilmesi gereken kısım iskemi.

**Sınırlama:** tek kat, tek tohum ve 5 tur; farklar kaba. 5. gün aynı işi beş katın hepsinde tekrarlıyor.

### 5. gün: aynı ağ beş katın hepsinde

**Ne yapıldı:** 4. günün tarifi (ResNet-18, 192 piksel, 5 tur, tek tohum) beş kez eğitildi. Her seferinde
bir kat dışarıda bırakılıp puanlandı; böylece geliştirme verisindeki 5.699 kesitin (561 tarama grubu) her
biri, kendi taramasını hiç görmemiş bir modelden puan aldı. 4. gündeki gibi her model, eğitim tarama
gruplarının sekizde birini yalnızca alarm eşiğini seçmek için ayırdı. Eğitim kat başına 15-17 dakika sürdü.

**Neden:** yaklaşık 110 taramalık tek bir kat küçük bir örnek; şanslı ya da şanssız bir kat sonucu
değiştirebilir. Beş kat, geliştirme verisinin tamamını kullanır ve skorun kattan kata ne kadar oynadığını gösterir.

| 5 katın tamamı | AUC, iskemi | AUC, kanama | %95 özgüllükte duyarlılık*, iskemi | ... kanama |
|----------------|------------:|------------:|--------------:|--------------:|
| ResNet-18 | 0,94 (0,92-0,96) | **0,97** (0,96-0,98) | %74 (65-82) | **%90** (82-94) |
| Orman: cihaz ayarları + görüntü öznitelikleri | **0,95** (0,93-0,97) | 0,93 (0,91-0,95) | **%76** (68-83) | %66 (54-77) |
| Orman: basit görüntü öznitelikleri | 0,91 (0,89-0,94) | 0,90 (0,87-0,93) | %70 (62-77) | %59 (50-68) |
| Orman: yalnızca cihaz ayarları | 0,88 (0,84-0,91) | 0,86 (0,82-0,90) | %55 (35-69) | %44 (28-62) |

\* Her katın eşiği, o katın kendi normal kesitlerinde belirlendi; böylece her model orada tam olarak %5
yanlış alarm veriyor (iyimser bir yöntem, yalnızca adil karşılaştırma için). Parantez içi: tarama gruplarını
bütün olarak çeken ve her çekilişte eşikleri yeniden belirleyen %95 bootstrap aralıkları.

![Beş katta AUC](figures/day05_crossval.png)

**Sonuç:** 4. günün bulgusu beş katın hepsinde geçerli. Ağ, **kanamada** en iyi ormandan daha iyi (AUC
+0,04; aralık +0,02 ile +0,06), **iskemide** ise değil (-0,01; aralık -0,03 ile +0,01). Ağın AUC'si kattan
kata iskemide 0,93 ile 0,97, kanamada 0,95 ile 0,99 arasında değişti.

**Dürüst eşik:** eşiği her modelin kendi ayırdığı taramalar seçtiğinde ağ, iskemik kesitlerin %81'ini
(76-86), kanamalıların %93'ünü (89-96) buldu; ama özgüllük %95 değil %92 (90-94) oldu ve kata göre %89 ile
%95 arasında değişti. Seçilen eşikler 0,10 ile 0,51 arasındaydı: aynı şekilde eğitilen beş model, aynı tür
kesite çok farklı olasılıklar veriyor.

**Tekrar kontrolü:** 0. kat, 4. günün ayarlarıyla yeniden eğitildi. AUC iki seferde de 0,96 oldu (0,956 ve
0,960), ama olasılıklar birebir aynı değildi (korelasyon 0,96): CPU'da eğitim tam olarak tekrarlanamıyor;
bu yüzden iki model arasındaki 0,01 civarındaki farklar pek bir şey ifade etmiyor. 17. gün farklı tohumlarla
tekrarlıyor.

**Proje için anlamı:** bu 5 katlı skor, 2. ve 3. haftanın referansı. Kanama iyi çözülüyor; iskemide ise ağ,
cihaz ayarlarını da gören basit bir modelden fazlasını gördüğünü henüz kanıtlayamadı.

**Sınırlama:** tek tohum ve 5 tur. Beş farklı modelin puanlarını tek bir AUC'de birleştirmek ağ için biraz
haksız, çünkü olasılıkları her katta aynı ölçekte değil; tek tek katların AUC ortalaması biraz daha yüksek
(0,94 ve 0,98).

### 6. gün: kesitler rastgele bölünürse ne olur?

**Ne yapıldı:** 5. günün ağı tam olarak aynı tarifle ve aynı 5.699 kesitle yeniden eğitildi. Yalnızca
bölme değişti: beş kat, sık yapılan bir kolaylıkla **kesit kesit**, kesitin hangi taramadan geldiğine
bakılmadan çekildi. Artık puanlanan kesitlerin %99,5'inin, aynı taramadan
komşu bir kesiti eğitim verisinde bulunuyor. Böylece her kesitin iki puanı oluyor, her bölmeden bir tane;
iki bölme tam olarak aynı kesitler üzerinde karşılaştırılıyor. Eğitim kat başına 13-15 dakika sürdü.

**Neden:** bu, planlanan makalenin 1. iddiası. Bir skor ancak modelin **yeni bir hastada** nasıl
çalışacağını öngörüyorsa işe yarar; yeni bir hastanın taraması ise hiçbir zaman eğitim verisinde olmaz.

| Aynı kesitler, 5 kat | AUC, iskemi | AUC, kanama | %95 özgüllükte duyarlılık*, iskemi | ... kanama |
|----------------------|------------:|------------:|--------------:|--------------:|
| Rastgele kesit bölmesi (sızıntılı) | 0,98 (0,97-0,99) | 0,99 (0,98-0,99) | %90 (86-94) | %95 (93-97) |
| Tarama düzeyinde bölme (5. gün) | 0,94 (0,92-0,96) | 0,97 (0,96-0,98) | %74 (65-82) | %90 (82-94) |

\* Eşik, 5. gündeki gibi her katın kendi normal kesitlerinde belirlendi. Parantez içi: tarama gruplarını
bütün olarak çeken %95 bootstrap aralıkları.

![Rastgele bölme ve tarama düzeyinde bölme](figures/day06_random_vs_scan.png)

**Sonuç:** rastgele bölme, aynı ağı açıkça daha iyi gösteriyor. **İskemide** AUC 0,04 artıyor (taramalar
eşli yeniden örneklenerek %95 aralık +0,02 ile +0,05), duyarlılık da %74'ten %90'a çıkıyor. **Kanamada**
kazanç daha küçük (AUC +0,01; aralık +0,005 ile +0,02). Rastgele bölmeyle ağ, iskemide en iyi ormanı da
geçmiş görünürdü (0,98'e karşı 0,95); 5. günde geçememişti.

**Gizli ikinci etki:** rastgele bölmede, ayrılan kesitlerden seçilen eşik sözünü tutuyor gibi görünüyordu
(özgüllük %92 yerine %94; 93-96), çünkü ayrılan o kesitler de sızıntılıydı. Sızıntılı bir bölme yalnızca
skoru değil, eşiğe duyduğumuz güveni de şişiriyor.

**Anlamı:** şişme tam da görevin en zor olduğu yerde en büyük. İskemi soluk görünür; aynı taramanın komşu
kesitini görmüş bir ağ, lezyonu değil hastayı tanıyabilir. Bu yüzden projedeki her sayı tarama düzeyinde
bölmeyle ölçülüyor.

**Sınırlama:** tek tohum ve katların tek bir rastgele çekilişi; CPU'da eğitim tam olarak tekrarlanamıyor
(5. gün), ama iskemideki 0,04'lük fark bu gürültünün yaklaşık dört katı. Gruplar hasta değil tarama
olduğu için tarama düzeyinde bölme bile hâlâ biraz iyimser olabilir.
