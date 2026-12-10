"""
Deney yürütücü: bir modeli bir senaryoda (random/template) tüm katlarda
eğitip test eder ve sonuçları ortak bir biçimde kaydeder.

Tüm modeller (TF-IDF, DistilBERT, BERT) bu fonksiyon üzerinden çalıştırılır.
Böylece hepsi birebir aynı bölmeler, aynı ölçütler ve aynı çıktı biçimiyle
değerlendirilir; karşılaştırma adil olur.

Çıktılar (results/ altında):
  sonuclar.json                         : tüm modellerin özet sonuçları (birleştirilerek güncellenir)
  tahminler_<model>_<senaryo>.csv       : her test satırı için gerçek ve tahmin edilen sınıf
  <model>_<senaryo>_cm.png              : tüm katların birleşik karışıklık matrisi
"""
from __future__ import annotations

import json
from typing import Callable

import numpy as np
import pandas as pd

from src import config
from src.evaluation import classification_metrics, save_confusion_matrix
from src.preprocessing import split_data

# fit_predict(fold, train_idx, test_idx) -> (y_pred, ek_bilgiler)
FitPredictFn = Callable[[int, np.ndarray, np.ndarray], tuple[np.ndarray, dict]]

RESULTS_FILE = "sonuclar.json"


def run_experiment(name: str, strategy: str, df: pd.DataFrame, y: np.ndarray,
                   class_names: list[str], fit_predict: FitPredictFn) -> dict:
    """
    Modeli config.EVAL_FOLDS[strategy] kat boyunca değerlendirir.

    fit_predict her kat için modeli eğitip test tahminlerini döndürür.
    İlk katta (fold=0) döndürdüğü ek bilgiler (hız, boyut vb.) verimlilik
    sonuçları olarak kaydedilir.
    """
    n_folds = config.EVAL_FOLDS[strategy]
    fold_metrics, prediction_rows, efficiency = [], [], {}

    for fold in range(n_folds):
        train_idx, test_idx = split_data(df, y, strategy, fold)
        print(f"\n=== {name} | {strategy} | kat {fold + 1}/{n_folds} | "
              f"eğitim {len(train_idx):,} / test {len(test_idx):,} ===")

        y_pred, extra = fit_predict(fold, train_idx, test_idx)
        y_test = y[test_idx]
        m = classification_metrics(y_test, y_pred, class_names)
        fold_metrics.append({"kat": fold, "makro_f1": m["makro_f1"],
                             "makro_kesinlik": m["makro_kesinlik"],
                             "makro_duyarlilik": m["makro_duyarlilik"],
                             "test_boyutu": len(test_idx)})
        if fold == 0:
            efficiency = extra
        print(f"Kat {fold + 1} makro F1: {m['makro_f1']:.4f}")

        prediction_rows.append(pd.DataFrame({
            "kat": fold,
            "text": df["text"].values[test_idx],
            "template": df["template"].values[test_idx],
            "gercek": [class_names[i] for i in y_test],
            "tahmin": [class_names[i] for i in y_pred],
        }))

    # --- Özet: katların ortalaması ve standart sapması
    f1s = np.array([fm["makro_f1"] for fm in fold_metrics])
    preds = pd.concat(prediction_rows, ignore_index=True)
    y_all_true = np.array([class_names.index(c) for c in preds["gercek"]])
    y_all_pred = np.array([class_names.index(c) for c in preds["tahmin"]])
    pooled = classification_metrics(y_all_true, y_all_pred, class_names)

    summary = {
        "model": name,
        "senaryo": strategy,
        "kat_sayisi": n_folds,
        "makro_f1_ortalama": float(f1s.mean()),
        "makro_f1_std": float(f1s.std(ddof=0)),
        "katlar": fold_metrics,
        "birlesik_sinif_raporu": pooled["sinif_raporu"],
        "verimlilik": efficiency,
    }
    print(f"\n>>> {name} | {strategy} | makro F1 = {f1s.mean():.4f} ± {f1s.std():.4f}")

    # --- Kayıt
    config.RESULTS_DIR.mkdir(exist_ok=True)
    preds.to_csv(config.RESULTS_DIR / f"tahminler_{name}_{strategy}.csv", index=False)
    title = f"{name} ({strategy}" + (f", {n_folds} kat)" if n_folds > 1 else ")")
    save_confusion_matrix(y_all_true, y_all_pred, class_names, title,
                          config.RESULTS_DIR / f"{name}_{strategy}_cm.png")

    path = config.RESULTS_DIR / RESULTS_FILE
    all_results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    all_results[f"{name}_{strategy}"] = summary
    path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
