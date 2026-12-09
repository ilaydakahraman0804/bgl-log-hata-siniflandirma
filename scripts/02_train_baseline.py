"""
Adım 2: Temel model (TF-IDF + Lojistik Regresyon) eğitimi ve değerlendirmesi.

Model iki senaryoda eğitilir ve test edilir:
  - random   : satır bazında bölme ("kolay sınav")
  - template : şablon bazında bölme ("zor sınav", görülmemiş mesaj kalıpları)

Çıktılar (results/ altında):
  - baseline_sonuclar.json        : başarı ve verimlilik ölçütleri
  - baseline_<senaryo>_cm.png     : karışıklık matrisleri
Model: saved_models/baseline_<senaryo>.joblib

Kullanım:
    python scripts/02_train_baseline.py
"""
import json

import _setup_path  # noqa: F401
import joblib
import pandas as pd

from src import config
from src.evaluation import (classification_metrics, measure_throughput,
                            pickle_size_mb, save_confusion_matrix)
from src.models.baseline import build_baseline
from src.preprocessing import encode_labels, split_data


def main():
    df = pd.read_csv(config.PROCESSED_PATH, keep_default_na=False)
    y, encoder = encode_labels(df)
    class_names = list(encoder.classes_)
    print(f"Sınıflar: {class_names} | Toplam örnek: {len(df):,}")

    config.MODELS_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    results = {}

    for strategy in ["random", "template"]:
        train_idx, test_idx = split_data(df, y, strategy)
        X_train, X_test = df["text"].iloc[train_idx].tolist(), df["text"].iloc[test_idx].tolist()
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"\n=== Senaryo: {strategy} | eğitim {len(train_idx):,} / test {len(test_idx):,} ===")
        print("Test kümesi sınıf dağılımı:",
              dict(zip(*[class_names, [int((y_test == i).sum()) for i in range(len(class_names))]])))

        model = build_baseline()
        model.fit(X_train, y_train)          # TF-IDF yalnızca eğitim verisiyle öğrenilir
        y_pred = model.predict(X_test)

        metrics = classification_metrics(y_test, y_pred, class_names)
        metrics["satir_per_saniye"] = measure_throughput(model.predict, X_test)
        metrics["model_boyutu_mb"] = pickle_size_mb(model)
        metrics["egitim_boyutu"], metrics["test_boyutu"] = len(train_idx), len(test_idx)
        results[strategy] = metrics

        print(f"Makro F1: {metrics['makro_f1']:.4f} | "
              f"Hız: {metrics['satir_per_saniye']:,.0f} satır/sn | "
              f"Boyut: {metrics['model_boyutu_mb']:.2f} MB")
        save_confusion_matrix(y_test, y_pred, class_names,
                              f"TF-IDF + LR ({strategy})",
                              config.RESULTS_DIR / f"baseline_{strategy}_cm.png")
        joblib.dump({"model": model, "classes": class_names},
                    config.MODELS_DIR / f"baseline_{strategy}.joblib")

    with open(config.RESULTS_DIR / "baseline_sonuclar.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n[bilgi] Sonuçlar results/baseline_sonuclar.json dosyasına kaydedildi.")


if __name__ == "__main__":
    main()
