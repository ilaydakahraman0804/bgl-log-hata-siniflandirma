"""
Adım 2: Temel model (TF-IDF + Lojistik Regresyon) eğitimi ve değerlendirmesi.

Senaryolar:
  - random   : satır bazında bölme, 1 kat ("kolay sınav")
  - template : şablon bazında bölme, 5 katlı çapraz doğrulama ("zor sınav")

Verimlilik ölçütleri (hız, boyut) ilk katta ölçülür.
İlk katın modeli saved_models/baseline_<senaryo>.joblib olarak kaydedilir.

Kullanım:
    python scripts/02_train_baseline.py
"""
import _setup_path  # noqa: F401
import joblib
import pandas as pd

from src import config
from src.evaluation import measure_throughput, pickle_size_mb
from src.experiment import run_experiment
from src.models.baseline import build_baseline
from src.preprocessing import encode_labels


def main():
    df = pd.read_csv(config.PROCESSED_PATH, keep_default_na=False)
    y, encoder = encode_labels(df)
    class_names = list(encoder.classes_)
    texts = df["text"].tolist()
    print(f"Sınıflar: {class_names} | Toplam örnek: {len(df):,}")
    config.MODELS_DIR.mkdir(exist_ok=True)

    for strategy in ["random", "template"]:
        def fit_predict(fold, train_idx, test_idx, strategy=strategy):
            X_train = [texts[i] for i in train_idx]
            X_test = [texts[i] for i in test_idx]
            model = build_baseline()
            model.fit(X_train, y[train_idx])     # TF-IDF yalnızca eğitim verisiyle öğrenilir
            y_pred = model.predict(X_test)
            extra = {}
            if fold == 0:
                cpu_sample = X_test[:config.CPU_BENCHMARK_SAMPLES]
                extra = {
                    "satir_per_saniye_cpu": measure_throughput(model.predict, cpu_sample),
                    "model_boyutu_mb": pickle_size_mb(model),
                }
                joblib.dump({"model": model, "classes": class_names},
                            config.MODELS_DIR / f"baseline_{strategy}.joblib")
                print(f"Hız (CPU): {extra['satir_per_saniye_cpu']:,.0f} satır/sn | "
                      f"Boyut: {extra['model_boyutu_mb']:.2f} MB")
            return y_pred, extra

        run_experiment("baseline", strategy, df, y, class_names, fit_predict)


if __name__ == "__main__":
    main()
