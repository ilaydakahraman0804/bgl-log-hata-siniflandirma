"""
Adım 5: Uygulamada kullanılacak modellerin eğitimi.

Değerlendirme (Adım 2-3) ile kullanım (uygulama) birbirinden ayrılmıştır:
  - Değerlendirmede modeller verinin bir kısmıyla eğitilip görmedikleri
    kısımla test edilir (başarıyı dürüstçe ölçmek için).
  - Uygulamada ise başarı zaten ölçülmüş olduğundan, modeller elimizdeki
    TÜM veriyle eğitilir; böylece mümkün olan en fazla örneği görmüş olurlar.

Eğitilen modeller:
  saved_models/app_baseline.joblib   (TF-IDF + Lojistik Regresyon)
  saved_models/app_distilbert/       (DistilBERT)

Bu script results/ klasöründeki değerlendirme sonuçlarına dokunmaz.

Kullanım (Colab'da GPU açıkken, ~3 dk):
    python scripts/05_train_app_models.py
"""
import _setup_path  # noqa: F401
import joblib
import pandas as pd

from src import config
from src.models.baseline import build_baseline
from src.models.transformer import train_transformer
from src.preprocessing import encode_labels


def main():
    df = pd.read_csv(config.PROCESSED_PATH, keep_default_na=False)
    y, encoder = encode_labels(df)
    class_names = list(encoder.classes_)
    texts = df["text"].tolist()
    config.MODELS_DIR.mkdir(exist_ok=True)
    print(f"Sınıflar: {class_names} | Eğitim örneği: {len(df):,}")

    print("\n[1/2] TF-IDF + Lojistik Regresyon eğitiliyor...")
    baseline = build_baseline()
    baseline.fit(texts, y)
    joblib.dump({"model": baseline, "classes": class_names},
                config.MODELS_DIR / "app_baseline.joblib")

    print("\n[2/2] DistilBERT eğitiliyor...")
    model, tokenizer, _ = train_transformer("distilbert", texts, y, len(class_names))
    model.config.id2label = dict(enumerate(class_names))
    model.config.label2id = {c: i for i, c in enumerate(class_names)}
    out_dir = config.MODELS_DIR / "app_distilbert"
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"\n[bilgi] Modeller {config.MODELS_DIR} klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
