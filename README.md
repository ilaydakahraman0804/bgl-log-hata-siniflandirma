# Sistem Loglarında Hafif Transformer Modelleriyle Hata Türü Sınıflandırma

YZL-405 Dönem Projesi · İlayda Kahraman (230206034) · OSTİM Teknik Üniversitesi

Bu proje, BGL (Blue Gene/L) süper bilgisayar log satırlarını **hata türüne göre**
(normal / çekirdek / uygulama / diğer) otomatik olarak sınıflandırır ve üç modeli
hem başarı hem verimlilik açısından karşılaştırır:

| Model | Rolü |
|---|---|
| TF-IDF + Lojistik Regresyon | Hızlı, sıklık tabanlı temel model |
| BERT-base | Büyük, bağlama duyarlı dil modeli |
| DistilBERT | Bilgi damıtma ile hafifletilmiş dil modeli (önerilen) |

## Değerlendirme senaryoları
- **random:** Satır bazında bölme. Aynı mesaj kalıbının farklı örnekleri hem eğitimde hem testte olabilir.
- **template:** Şablon bazında bölme. Model test sırasında **hiç görmediği** mesaj kalıplarıyla karşılaşır; veri sızıntısını önler ve gerçekçi bir değerlendirme sağlar.

## Klasör yapısı
```
src/
  config.py            # Tüm ayarlar (yollar, tohum, etiket aileleri)
  data_loading.py      # İndirme (MD5 doğrulamalı) ve ham log okuma
  preprocessing.py     # Etiket türetme, maskeleme, tekrar temizleme, bölme
  evaluation.py        # Makro F1, hız ve boyut ölçümleri, karışıklık matrisi
  models/baseline.py   # TF-IDF + Lojistik Regresyon
scripts/
  00_download_data.py  # Veriyi indir
  01_eda.py            # Veri analizi + ön işleme
  02_train_baseline.py # Temel modeli eğit ve değerlendir
notebooks/
  colab_calistir.ipynb # Google Colab'da uçtan uca çalıştırma
results/               # Sonuçlar ve grafikler
```

## Çalıştırma
```bash
pip install -r requirements.txt
python scripts/00_download_data.py
python scripts/01_eda.py
python scripts/02_train_baseline.py
```
Tüm rastgele işlemler `src/config.py` içindeki `RANDOM_SEED = 42` ile sabitlenmiştir.

## Veri seti
BGL, [Loghub](https://github.com/logpai/loghub) koleksiyonundan alınmıştır
(Zenodo kaydı 8196385). Veri boyutu nedeniyle depoya eklenmemiştir;
`scripts/00_download_data.py` ile indirilir ve MD5 ile doğrulanır.
