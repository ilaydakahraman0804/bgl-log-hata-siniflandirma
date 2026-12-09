"""
Temel (baseline) model: TF-IDF + Lojistik Regresyon.

Neden bu model?
  - Metin sınıflandırmada en yaygın, hızlı ve yorumlanabilir referans noktasıdır.
  - Kelimelerin anlamını değil, sıklık örüntülerini öğrenir. Bu yüzden BERT
    tabanlı modellerin "anlam" avantajını ölçmek için doğal bir karşılaştırma
    noktası sağlar (literatürde [6] ve [17] numaralı çalışmalarda da benzer
    sıklık tabanlı gösterimler kullanılmıştır).

Veri sızıntısı önlemi: TF-IDF sözlüğü ve IDF ağırlıkları bir sklearn
Pipeline içinde tanımlanır; böylece `fit` yalnızca eğitim verisiyle yapılır,
test verisi sözlüğe hiç karışmaz.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config


def build_baseline() -> Pipeline:
    """TF-IDF + Lojistik Regresyon boru hattını oluşturur."""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"<\w+>|[A-Za-z_]+",  # <NUM>, <HEX> gibi belirteçler tek kelime sayılır
        ngram_range=(1, 2),                  # tek kelimeler + ikili kelime grupları
        sublinear_tf=True,                   # tekrar eden kelimelerin etkisini log ile yumuşatır
    )
    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",             # sınıf dengesizliğine karşı ağırlıklandırma
        random_state=config.RANDOM_SEED,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])
