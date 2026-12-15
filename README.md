# Sistem Loglarında Hafif Transformer Modelleriyle Hata Türü Sınıflandırma

YZL-405 Dönem Projesi · İlayda Kahraman (230206034) · OSTİM Teknik Üniversitesi

Bu proje, BGL (Blue Gene/L) süper bilgisayar log satırlarını **hata türüne göre**
(normal / çekirdek / uygulama) otomatik olarak sınıflandırır ve üç modeli
hem başarı hem verimlilik açısından karşılaştırır:

| Model | Rolü |
|---|---|
| TF-IDF + Lojistik Regresyon | Hızlı, sıklık tabanlı temel model |
| BERT-base | Büyük, bağlama duyarlı dil modeli |
| DistilBERT | Bilgi damıtma ile hafifletilmiş dil modeli (önerilen) |

## Değerlendirme senaryoları
- **random:** Satır bazında bölme. Aynı mesaj kalıbının farklı örnekleri hem eğitimde hem testte olabilir.
- **template:** Şablon bazında bölme, **5 katlı çapraz doğrulama**. Model test sırasında **hiç görmediği** mesaj kalıplarıyla karşılaşır; veri sızıntısını önler ve gerçekçi bir değerlendirme sağlar. Sonuçlar ortalama ± standart sapma olarak raporlanır.

## Klasör yapısı
```
src/
  config.py              # Tüm ayarlar (yollar, tohum, etiket aileleri, model ayarları)
  data_loading.py        # İndirme (MD5 doğrulamalı) ve ham log okuma
  preprocessing.py       # Etiket türetme, maskeleme, tekrar temizleme, bölme
  experiment.py          # Ortak deney yürütücü (katlar, ölçütler, kayıt)
  evaluation.py          # Makro F1, hız ve boyut ölçümleri, karışıklık matrisi
  models/baseline.py     # TF-IDF + Lojistik Regresyon
  models/transformer.py  # BERT / DistilBERT ince ayarı
scripts/
  00_download_data.py    # Veriyi indir
  01_eda.py              # Veri analizi + ön işleme
  02_train_baseline.py   # Temel modeli eğit ve değerlendir
  03_train_transformer.py# BERT / DistilBERT eğit ve değerlendir (GPU)
  04_compare.py          # Karşılaştırma tablosu, grafik ve yanlış alarm analizi
  05_train_app_models.py # Demo modellerini tüm veriyle eğit
  06_demo.py             # Terminal demosu: iki modelin canlı karşılaştırması
notebooks/
  colab_calistir.ipynb   # Google Colab'da uçtan uca çalıştırma
results/                 # Sonuçlar ve grafikler
```

## Çalıştırma
```bash
pip install -r requirements.txt
python scripts/00_download_data.py
python scripts/01_eda.py
python scripts/02_train_baseline.py
python scripts/03_train_transformer.py --model distilbert   # GPU önerilir
python scripts/03_train_transformer.py --model bert
python scripts/04_compare.py
python scripts/05_train_app_models.py   # demo için
python scripts/06_demo.py --examples
```
Colab'da tek tıkla açmak için:
https://colab.research.google.com/github/ilaydakahraman0804/bgl-log-hata-siniflandirma/blob/main/notebooks/colab_calistir.ipynb

Tüm rastgele işlemler `src/config.py` içindeki `RANDOM_SEED = 42` ile sabitlenmiştir;
tüm modeller birebir aynı eğitim/test bölmeleriyle değerlendirilir.

## Veri seti
BGL, [Loghub](https://github.com/logpai/loghub) koleksiyonundan alınmıştır
(Zenodo kaydı 8196385). Veri boyutu nedeniyle depoya eklenmemiştir;
`scripts/00_download_data.py` ile indirilir ve MD5 ile doğrulanır.
