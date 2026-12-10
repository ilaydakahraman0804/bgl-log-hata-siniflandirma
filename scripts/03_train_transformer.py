"""
Adım 3: BERT ve DistilBERT'in ince ayarı ve değerlendirilmesi.

Her model iki senaryoda (random, template) eğitilir ve test edilir.
Hız iki ortamda ölçülür:
  - GPU: tüm test kümesi üzerinde
  - CPU: adil karşılaştırma için (temel model de CPU'da çalışır) test
         kümesinden alınan sabit sayıda örnek üzerinde

Çıktılar (results/ altında):
  - transformer_sonuclar.json     : başarı ve verimlilik ölçütleri
  - <model>_<senaryo>_cm.png      : karışıklık matrisleri
Model: saved_models/<model>_<senaryo>/

Kullanım (Colab'da GPU açıkken):
    python scripts/03_train_transformer.py                    # iki model, iki senaryo
    python scripts/03_train_transformer.py --model distilbert  # yalnızca DistilBERT
    python scripts/03_train_transformer.py --strategy template
"""
import argparse
import json

import _setup_path  # noqa: F401
import pandas as pd
import torch

from src import config
from src.evaluation import classification_metrics, measure_throughput, save_confusion_matrix
from src.models.transformer import (count_parameters, get_device, model_size_mb,
                                    predict, train_transformer)
from src.preprocessing import encode_labels, split_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["distilbert", "bert", "all"], default="all")
    parser.add_argument("--strategy", choices=["random", "template", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()

    models = list(config.TRANSFORMER_MODELS) if args.model == "all" else [args.model]
    strategies = ["random", "template"] if args.strategy == "all" else [args.strategy]

    df = pd.read_csv(config.PROCESSED_PATH, keep_default_na=False)
    y, encoder = encode_labels(df)
    class_names = list(encoder.classes_)
    print(f"Sınıflar: {class_names} | Toplam örnek: {len(df):,} | Cihaz: {get_device()}")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.MODELS_DIR.mkdir(exist_ok=True)
    results_path = config.RESULTS_DIR / "transformer_sonuclar.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}

    for model_key in models:
        for strategy in strategies:
            train_idx, test_idx = split_data(df, y, strategy)   # temel modelle AYNI bölme
            X_train, X_test = df["text"].iloc[train_idx].tolist(), df["text"].iloc[test_idx].tolist()
            y_train, y_test = y[train_idx], y[test_idx]
            print(f"\n=== {model_key} | {strategy} | eğitim {len(train_idx):,} / test {len(test_idx):,} ===")

            model, tokenizer, history = train_transformer(model_key, X_train, y_train,
                                                          len(class_names), args.epochs)
            device = get_device()
            y_pred = predict(model, tokenizer, X_test, device)
            metrics = classification_metrics(y_test, y_pred, class_names)
            metrics["egitim_kaybi"] = history

            # Hız ölçümü: önce mevcut cihazda (GPU), sonra CPU'da
            metrics[f"satir_per_saniye_{device.type}"] = measure_throughput(
                lambda t: predict(model, tokenizer, t, device), X_test, n_repeats=2)
            cpu_sample = X_test[:config.CPU_BENCHMARK_SAMPLES]
            model_cpu = model.to("cpu")
            metrics["satir_per_saniye_cpu"] = measure_throughput(
                lambda t: predict(model_cpu, tokenizer, t, torch.device("cpu")), cpu_sample, n_repeats=1)
            metrics["model_boyutu_mb"] = model_size_mb(model)
            metrics["parametre_sayisi"] = count_parameters(model)
            metrics["egitim_boyutu"], metrics["test_boyutu"] = len(train_idx), len(test_idx)

            print(f"Makro F1: {metrics['makro_f1']:.4f} | "
                  f"Hız (CPU): {metrics['satir_per_saniye_cpu']:,.0f} satır/sn | "
                  f"Boyut: {metrics['model_boyutu_mb']:.1f} MB")

            save_confusion_matrix(y_test, y_pred, class_names, f"{model_key} ({strategy})",
                                  config.RESULTS_DIR / f"{model_key}_{strategy}_cm.png")
            out_dir = config.MODELS_DIR / f"{model_key}_{strategy}"
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

            results[f"{model_key}_{strategy}"] = metrics
            results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            del model, model_cpu
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"\n[bilgi] Sonuçlar {results_path} dosyasına kaydedildi.")


if __name__ == "__main__":
    main()
