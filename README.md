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

> **Not:** Zenodo zaman zaman bulut sunucularından (ör. Colab) gelen indirmeleri
> `403 Forbidden` ile reddedebilir. Bu durumda `BGL.zip` dosyasını tarayıcıdan
> https://zenodo.org/records/8196385/files/BGL.zip?download=1 adresinden indirip
> `data/` klasörüne koyun ve `00_download_data.py` betiğini tekrar çalıştırın
> (betik indirmeyi atlar, MD5 kontrolü yapıp `BGL.log` dosyasını çıkarır).

## Ön işleme özeti
- 4.713.493 satır okundu; 10 alana bölünemeyen 34.470 bozuk satır atıldı (**eksik veri**).
- Etiketler alarm kategorisinden türetildi: `-` → normal, `KERN*` → çekirdek, `APP*` → uygulama.
  Yalnızca 271 satırlık "diğer" ailesi (LINK/MAS/MON/MMCS) istatistiksel olarak anlamlı
  olmadığından kapsam dışı bırakıldı.
- IP, düğüm adı, onaltılık sayı, dosya yolu ve sayılar maskelenerek mesaj **şablonları** çıkarıldı.
- Tekrarlanan satırlar silindi ve her şablondan en fazla 200 örnek alındı
  (son veri: 34.459 satır, 14.611 şablon; normal 31.911 · uygulama 1.625 · çekirdek 923).
- Model girdisi yalnızca mesaj metnidir; bileşen/seviye alanları kısayol öğrenmeyi
  önlemek için kullanılmadı.

## Sonuçlar
Makro F1 (template: 5 katlı ortalama ± standart sapma). Hızlar 1000 satırlık ölçümle,
satır/saniye cinsindendir.

| Model | Random F1 | Template F1 | CPU hızı | GPU hızı (T4) | Boyut |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.995 | **0.924 ± 0.044** | **74.210** | – | **0.26 MB** |
| DistilBERT | 0.990 | 0.884 ± 0.068 | 16 | 530 | 255 MB (67 M parametre) |
| BERT-base | 0.988 | 0.904 ± 0.073 | 9 | 271 | 418 MB (109 M parametre) |

**Temel bulgular**
1. **DistilBERT, BERT'in başarısının ~%98'ini yaklaşık 2 kat hızla ve %60 boyutla korur.**
2. Hiç görülmemiş şablonlarda (template) **TF-IDF iki transformer modelini de geçer.**
3. Yanlış alarm analizi (`results/yanlis_alarm_analizi.csv`): Transformer modelleri,
   anlamca birbirine çok benzeyen ama farklı etiketli mesajları karıştırır.
   Örn. normal etiketli *"NFS Mount failed ... retrying"* ile çekirdek hatası etiketli
   *"Lustre mount FAILED ..."*. BGL'de etiketler anlamdan çok sistem kurallarına
   ve mesajın kaynağına bağlı olduğu için anlamsal genelleme bu veri setinde
   avantaj yerine dezavantaj olabilmektedir.
4. Template senaryosundaki yüksek standart sapma, hata ailelerindeki şablon sayısının
   azlığından (~60) kaynaklanır; hangi şablonun testte olduğu sonucu belirgin biçimde etkiler.

Ayrıntılı sonuçlar: `results/sonuclar.json`, `results/karsilastirma.png`,
karışıklık matrisleri `results/*_cm.png`.
