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
- [ ] Day 2: preprocessing from DICOM (real density in HU) and a lesion table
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

---

## Türkçe

Kontrastsız beyin BT kesitlerinde inme tespit eden 3 haftalık bir proje. Önce
**inme var / yok**, sonra **iskemik / hemorajik** ayrımı yapılacak. Amaç, skoruna güvenilebilen
iyi bir model; bu yüzden eğitimden önce veri sızıntısı ele alınıyor.

> Eğitim ve araştırma amaçlıdır, tıbbi cihaz değildir. Yapay zekâ desteğiyle geliştirilmiştir.

### Plan

**1. hafta: güvenilir bir başlangıç modeli**
- [x] 1. gün: veri denetimi ve tarama düzeyinde bölme
- [ ] 2. gün: DICOM'dan ön işleme (gerçek yoğunluk, HU) ve lezyon tablosu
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
