# Stroke Detection on Brain CT

[English](#english) · [Türkçe](#türkçe)

## English

A 3-week project that detects stroke on non-contrast brain CT slices, first as
**stroke / no stroke**, then as **ischemic / hemorrhagic**. The goal is a good model whose
score can be trusted, so data leakage is handled before any training.

> Educational research work, not a medical device. Developed with AI support.

### Plan

**Week 1: a trustworthy baseline**
- [x] Day 1: data audit and leakage-aware split
- [ ] Day 2: preprocessing and data loader
- [ ] Day 3: classical baseline (hand-made features + logistic regression)
- [ ] Day 4: CNN baseline (pretrained ResNet-18), one fold
- [ ] Day 5: 5-fold cross-validation with confidence intervals
- [ ] Day 6: random split vs. grouped split: how much does leakage inflate the score?
- [ ] Day 7: week 1 report

**Week 2: a better model**
- [ ] Day 8: CT-appropriate augmentation
- [ ] Day 9: EfficientNet-B0
- [ ] Day 10: CNN + transformer hybrid
- [ ] Day 11: left-right brain asymmetry as an extra input
- [ ] Day 12: ischemic vs. hemorrhagic classification
- [ ] Day 13: ensemble, probability calibration and decision threshold
- [ ] Day 14: week 2 report

**Week 3: can we trust it, and can it run on a small device?**
- [ ] Day 15: Grad-CAM: where does the model look?
- [ ] Day 16: error analysis and shortcut tests
- [ ] Day 17: robustness to noise, rotation and contrast changes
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
For convenience, the download script takes the PNG files from a third-party GitHub mirror at a fixed
commit. The mirror also has 200 `External_Test` images without labels; they are not used here.

### Run

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/day01_audit.py
pytest
```

### Day 1: data audit and leakage-aware split

| Class | Slices |
|-------|-------:|
| Normal (includes chronic ischemic findings) | 4,427 |
| Ischemia | 1,130 |
| Bleeding | 1,093 |
| **Total** | **6,650** |

![Data audit](figures/day01_audit.png)

**Finding:** with an ordinary random 5-fold split, **34%** of the slices would have a near twin
(thumbnail correlation above 0.95) in the training folds. The model could then score well by
remembering instead of learning.

**Solution:** slices are put in one group if the whole images are near twins, if the cropped heads
are near twins, or if they share an unusual image size. A group never crosses folds. One seventh
of the data is locked as a test set and will be used only once, on Day 19.

**Important limitation:** the public images have no patient IDs. The dataset paper reports 819
patients, while this method finds 4,678 groups. So slices of one patient **do** still end up in
different folds, including the test set. Scores here must be read as slice-level and optimistic,
not as performance on new patients. Looser grouping was tried, but it starts to merge unrelated patients.

---

## Türkçe

Kontrastsız beyin BT kesitlerinde inme tespit eden 3 haftalık bir proje. Önce
**inme var / yok**, sonra **iskemik / hemorajik** ayrımı yapılacak. Amaç, skoruna güvenilebilen
iyi bir model; bu yüzden eğitimden önce veri sızıntısı ele alınıyor.

> Eğitim ve araştırma amaçlıdır, tıbbi cihaz değildir. Yapay zekâ desteğiyle geliştirilmiştir.

### Plan

**1. hafta: güvenilir bir başlangıç modeli**
- [x] 1. gün: veri denetimi ve sızıntıyı azaltan bölme
- [ ] 2. gün: ön işleme ve veri yükleyici
- [ ] 3. gün: klasik yöntem (elle çıkarılan öznitelikler + lojistik regresyon)
- [ ] 4. gün: CNN başlangıç modeli (ön eğitimli ResNet-18), tek kat
- [ ] 5. gün: güven aralıklarıyla 5 katlı çapraz doğrulama
- [ ] 6. gün: rastgele bölme ile gruplu bölme: sızıntı skoru ne kadar şişiriyor?
- [ ] 7. gün: 1. hafta raporu

**2. hafta: daha iyi bir model**
- [ ] 8. gün: BT'ye uygun veri artırma
- [ ] 9. gün: EfficientNet-B0
- [ ] 10. gün: CNN + transformer hibrit modeli
- [ ] 11. gün: ek girdi olarak beynin sağ-sol asimetrisi
- [ ] 12. gün: iskemik / hemorajik sınıflandırma
- [ ] 13. gün: model birleştirme, olasılık kalibrasyonu ve karar eşiği
- [ ] 14. gün: 2. hafta raporu

**3. hafta: modele güvenebilir miyiz, küçük bir cihazda çalışır mı?**
- [ ] 15. gün: Grad-CAM: model nereye bakıyor?
- [ ] 16. gün: hata analizi ve kestirme yol testleri
- [ ] 17. gün: gürültü, dönme ve kontrast değişimine dayanıklılık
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
kullanmadan önce portalın kullanım koşullarına bakın. Kolaylık için indirme betiği, PNG dosyalarını
üçüncü tarafa ait bir GitHub kopyasından sabit bir sürümle alır. Kopyadaki etiketsiz 200
`External_Test` görüntüsü burada kullanılmıyor.

### Çalıştırma

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/day01_audit.py
pytest
```

### 1. gün: veri denetimi ve sızıntıyı azaltan bölme

| Sınıf | Kesit |
|-------|------:|
| Normal (kronik iskemik bulgular dahil) | 4.427 |
| İskemi | 1.130 |
| Kanama | 1.093 |
| **Toplam** | **6.650** |

![Veri denetimi](figures/day01_audit.png)

**Bulgu:** sıradan bir rastgele 5 katlı bölmede kesitlerin **%34**'ünün çok benzer bir ikizi
(küçük resim korelasyonu 0,95'in üzerinde) eğitim katlarında yer alırdı. Model böylece
öğrenmeden, ezberleyerek yüksek skor alabilirdi.

**Çözüm:** görüntünün tamamı ya da kırpılmış kafa bölgesi çok benziyorsa veya alışılmadık bir
görüntü boyutu ortaksa kesitler aynı gruba konur. Bir grubun kesitleri asla farklı katlara
dağılmaz. Verinin yedide biri test seti olarak kilitlendi; yalnızca 19. günde, tek bir kez
kullanılacak.

**Önemli sınırlama:** açık görüntülerde hasta numarası yok. Veri setinin makalesi 819 hasta
bildiriyor, bu yöntem ise 4.678 grup buluyor. Yani aynı hastanın kesitleri, test seti dahil,
farklı katlara **hâlâ** düşebiliyor. Buradaki skorlar kesit düzeyinde ve iyimser okunmalı; yeni
hastalardaki başarı olarak yorumlanmamalı. Daha gevşek gruplama denendi, ancak ilgisiz hastaları
birleştirmeye başladı.
