"""
Proje genelinde kullanılan ayarlar.

Tüm sabitler (dosya yolları, rastgelelik tohumu, etiket aileleri, bölme
oranları) tek bir yerde tutulur. Böylece deneyler tekrar üretilebilir ve
bir ayarı değiştirmek için tek bir dosyayı düzenlemek yeterlidir.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Dosya yolları
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "saved_models"

RAW_LOG_PATH = DATA_DIR / "BGL.log"              # Ham log dosyası
PROCESSED_PATH = DATA_DIR / "bgl_processed.csv"   # Ön işlenmiş veri

# ---------------------------------------------------------------------------
# Veri kaynağı (Loghub, Zenodo kaydı 8196385)
# ---------------------------------------------------------------------------
BGL_URL = "https://zenodo.org/records/8196385/files/BGL.zip?download=1"
BGL_ZIP_MD5 = "4452953c470f2d95fcb32d5f6e733f7a"  # İndirilen dosyanın bütünlük kontrolü

# ---------------------------------------------------------------------------
# Tekrar üretilebilirlik
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Etiketler
# ---------------------------------------------------------------------------
# BGL'de her satırın ilk sütunu uyarı kategorisidir; "-" uyarı olmayan
# (normal) satırları gösterir. Kategori adlarının önekleri hatanın hangi
# katmandan geldiğini belirtir. Tek mesajdan oluşan kategorileri ayrı ayrı
# öğrenmek/test etmek mümkün olmadığı için kategoriler ailelere toplanır.
NORMAL_LABEL = "-"
FAMILY_PREFIXES = {
    "KERN": "cekirdek",   # İşletim sistemi çekirdeği / donanım kaynaklı hatalar
    "APP": "uygulama",    # Uygulama (iş) kaynaklı hatalar
}
NORMAL_FAMILY = "normal"
OTHER_FAMILY = "diger"    # Diğer önekler (ör. ağ bağlantısı, izleme servisleri)

# Deneylerden çıkarılan aileler. "diger" ailesi tüm veride yalnızca 271 satır
# (ön işleme sonrası 27 satır, 15 farklı şablon) içerdiği ve birbiriyle ilgisiz
# hata türlerinden (ağ, izleme, yönetim) oluştuğu için güvenilir şekilde
# öğrenilemez ve değerlendirilemez; bu nedenle kapsam dışı bırakılmıştır.
EXCLUDED_FAMILIES = ["diger"]

# Modelin tahmin edeceği hedef: "family" (aile) veya "category" (ham kategori)
TARGET = "family"

# ---------------------------------------------------------------------------
# Ön işleme
# ---------------------------------------------------------------------------
# Aynı mesaj kalıbından (şablondan) en fazla kaç satır tutulacağı.
# BGL'de bazı kalıplar yüz binlerce kez tekrar eder; sınır koymak hem
# sınıf dengesizliğini azaltır hem de BERT eğitim süresini makul tutar.
MAX_ROWS_PER_TEMPLATE = 200

# Test kümesinin oranı (1 / TEST_FOLDS = %20)
TEST_FOLDS = 5

# Her senaryoda kaç kat (fold) değerlendirileceği.
#   random  : 1 kat yeterli (aynı şablonların örnekleri her iki kümede de
#             bulunduğundan sonuçlar bölmeye pek duyarlı değildir).
#   template: 5 katlı çapraz doğrulama. Hata ailelerindeki şablon sayısı az
#             olduğundan (çekirdek 45, uygulama 17) tek bir bölmenin sonucu,
#             hangi şablonların teste düştüğüne aşırı bağlıdır. 5 katta her
#             şablon tam bir kez test edilir; ortalama ± standart sapma
#             raporlanır.
EVAL_FOLDS = {"random": 1, "template": 5}

# ---------------------------------------------------------------------------
# Transformer modelleri (BERT / DistilBERT)
# ---------------------------------------------------------------------------
# Hugging Face model adları. Her ikisi de İngilizce metinle önceden eğitilmiş,
# büyük/küçük harf duyarsız ("uncased") modellerdir; BGL log mesajları
# İngilizce olduğu için uygundur.
TRANSFORMER_MODELS = {
    "distilbert": "distilbert-base-uncased",  # ~66M parametre (önerilen hafif model)
    "bert": "bert-base-uncased",              # ~110M parametre (büyük model)
}
MAX_LENGTH = 64          # Bir log satırından alınacak en fazla token (log mesajları kısadır)
BATCH_SIZE = 32          # Bir adımda işlenen örnek sayısı
EPOCHS = 2               # Eğitim verisinin üzerinden kaç kez geçileceği
LEARNING_RATE = 2e-5     # İnce ayar için standart öğrenme oranı
WARMUP_RATIO = 0.1       # Eğitimin ilk %10'unda öğrenme oranı yavaşça artırılır
CPU_BENCHMARK_SAMPLES = 1000  # CPU hız ölçümünde kullanılacak örnek sayısı
