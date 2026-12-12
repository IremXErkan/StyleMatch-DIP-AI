# StyleMatch: Intelligent Fashion Analysis Using DIP and AI

Kıyafet görüntülerini analiz ederek **kategori**, **baskın renk** ve **desen** bilgisini çıkaran, kıyafetleri dijital bir gardıropta düzenleyen ve **renk uyumuna göre kombin önerisi** sunan bir sistem.

Görüntü İşleme dersi final projesi.

## Amaç

Klasik dijital görüntü işleme (DIP) teknikleri ile yapay zekâ tabanlı sınıflandırmayı birleştirmek ve farklı **aydınlatma** ve **arka plan** koşullarında, ön işleme **öncesi ve sonrası** şunları karşılaştırmak:

- sınıflandırma doğruluğu (accuracy, makro F1)
- renk tutarlılığı (CIEDE2000 ΔE)
- segmentasyon kalitesi (IoU)

## Sistem akışı

```
Görüntü
  → Arka plan segmentasyonu   (GrabCut / Otsu + morfoloji / U²-Net)
  → Aydınlatma düzeltme       (Gray World, White Patch, LAB-L üzerinde CLAHE, Retinex)
  → Renk analizi              (HSV/LAB, renk histogramı, LAB'de K-means)
  → Doku çıkarımı             (LBP, GLCM, Gabor, FFT)
  → Sınıflandırma             (CNN transfer öğrenme + klasik özellik + SVM/RF)
  → Dijital gardırop          (SQLite/JSON)
  → Kombin önerisi            (renk çarkı uyumu + desen/kategori kuralları)
```

## Klasör yapısı

```
stylematch/
  preprocessing/   segmentasyon ve aydınlatma düzeltme
  analysis/        renk ve doku analizi
  classification/  kategori ve desen sınıflandırıcıları
  wardrobe/        gardırop veritabanı ve kombin motoru
app/               Streamlit arayüzü
experiments/       öncesi/sonrası deney betikleri
notebooks/         keşif ve görselleştirme
data/              veri setleri (git'e eklenmez)
models/            eğitilmiş modeller (git'e eklenmez)
reports/           rapor, tablolar, şekiller
tests/             birim testleri
```

## Kurulum

```bash
git clone https://github.com/<kullanici>/stylematch-dip-ai.git
cd stylematch-dip-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Veri setleri

- DeepFashion / DeepFashion2: kategori ve öznitelikler
- Fashionpedia: desen ve öznitelik etiketleri
- Fashion Product Images (Kaggle): temiz arka planlı ürün fotoğrafları
- Kendi çektiğimiz fotoğraflar: farklı ışık ve arka plan koşulları (`data/test_conditions/`)

Veri dosyaları boyut nedeniyle repoya eklenmez; `data/README.md` dosyasına bakın.

## Ekip

| İsim | Sorumluluk |
|------|------------|
|      |            |
|      |            |

## Yol haritası

- [ ] Veri toplama ve kendi fotoğraflarımızın çekimi
- [ ] Segmentasyon modülü
- [ ] Aydınlatma düzeltme modülü
- [ ] Renk analizi (baskın renkler, renk adlandırma)
- [ ] Doku özellikleri (LBP, GLCM, Gabor, FFT)
- [ ] Kategori ve desen sınıflandırıcıları
- [ ] Gardırop ve kombin motoru
- [ ] Streamlit arayüzü
- [ ] Öncesi/sonrası deneyleri ve sonuç tabloları
- [ ] Rapor ve sunum
