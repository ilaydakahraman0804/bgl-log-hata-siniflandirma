"""
Adım 3: BERT ve DistilBERT'in ince ayarı ve değerlendirilmesi.

Temel modelle birebir aynı bölmeler kullanılır:
  - random   : 1 kat
  - template : 5 katlı çapraz doğrulama (her katta model sıfırdan eğitilir)

Verimlilik ölçütleri ilk katta ölçülür:
  - GPU hızı: ilk katın tüm test kümesi üzerinde
  - CPU hızı: adil karşılaştırma için (temel model de CPU'da ölçülür)
              test kümesinden alınan sabit sayıda örnek üzerinde
İlk katın modeli saved_models/<model>_<senaryo>/ altına kaydedilir.

Kullanım (Colab'da GPU açıkken):
    python scripts/03_train_transformer.py --model distilbert
    python scripts/03_train_transformer.py --model bert
    python scripts/03_train_transformer.py --model distilbert --strategy template
"""
import argparse

import _setup_path  # noqa: F401
import pandas as pd
import torch

from src import config
from src.evaluation import measure_throughput
from src.experiment import run_experiment
from src.models.transformer import (count_parameters, get_device, model_size_mb,
                                    predict, train_transformer)
from src.preprocessing import encode_labels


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
    texts = df["text"].tolist()
    device = get_device()
    print(f"Sınıflar: {class_names} | Toplam örnek: {len(df):,} | Cihaz: {device}")
    config.MODELS_DIR.mkdir(exist_ok=True)

    for model_key in models:
        for strategy in strategies:
            def fit_predict(fold, train_idx, test_idx, model_key=model_key, strategy=strategy):
                X_train = [texts[i] for i in train_idx]
                X_test = [texts[i] for i in test_idx]
                model, tokenizer, history = train_transformer(
                    model_key, X_train, y[train_idx], len(class_names), args.epochs)
                y_pred = predict(model, tokenizer, X_test, device)

                extra = {}
                if fold == 0:
                    extra["egitim_kaybi"] = history
                    extra[f"satir_per_saniye_{device.type}"] = measure_throughput(
                        lambda t: predict(model, tokenizer, t, device), X_test, n_repeats=2)
                    out_dir = config.MODELS_DIR / f"{model_key}_{strategy}"
                    model.save_pretrained(out_dir)
                    tokenizer.save_pretrained(out_dir)
                    model.to("cpu")
                    extra["satir_per_saniye_cpu"] = measure_throughput(
                        lambda t: predict(model, tokenizer, t, torch.device("cpu")),
                        X_test[:config.CPU_BENCHMARK_SAMPLES], n_repeats=1)
                    extra["model_boyutu_mb"] = model_size_mb(model)
                    extra["parametre_sayisi"] = count_parameters(model)
                    print(f"Hız (CPU): {extra['satir_per_saniye_cpu']:,.0f} satır/sn | "
                          f"Boyut: {extra['model_boyutu_mb']:.1f} MB")

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return y_pred, extra

            run_experiment(model_key, strategy, df, y, class_names, fit_predict)


if __name__ == "__main__":
    main()
