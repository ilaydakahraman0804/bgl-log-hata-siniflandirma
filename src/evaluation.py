"""
Değerlendirme modülü.

Başarı ölçütleri : makro F1 (temel ölçüt), kesinlik, duyarlılık, sınıf bazında rapor.
Verimlilik ölçütleri: model boyutu (MB) ve çıkarım hızı (saniyede log satırı).

Makro F1 neden? Veri dengesizdir (normal satırlar çoğunlukta). Doğruluk
(accuracy) her şeye "normal" diyen bir modeli bile başarılı gösterebilir.
Makro F1 her sınıfa eşit ağırlık verdiği için az örnekli hata türlerindeki
başarıyı da görünür kılar.
"""
from __future__ import annotations

import os
import pickle
import tempfile
import time
from typing import Callable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             f1_score, precision_score, recall_score)


def classification_metrics(y_true, y_pred, class_names: Sequence[str]) -> dict:
    """Başarı ölçütlerini sözlük olarak döndürür."""
    labels = list(range(len(class_names)))
    return {
        "makro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "makro_kesinlik": precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "makro_duyarlilik": recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "sinif_raporu": classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                              zero_division=0, output_dict=True),
    }


def measure_throughput(predict_fn: Callable[[list[str]], object], texts: list[str],
                       n_repeats: int = 3) -> float:
    """
    Çıkarım hızını ölçer: saniyede işlenen log satırı sayısı.
    Ölçüm birkaç kez tekrarlanıp en iyi (en kararlı) değer alınır.
    """
    best = float("inf")
    for _ in range(n_repeats):
        start = time.perf_counter()
        predict_fn(texts)
        best = min(best, time.perf_counter() - start)
    return len(texts) / best


def pickle_size_mb(obj) -> float:
    """Bir Python nesnesinin diske kaydedildiğindeki boyutunu (MB) ölçer."""
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        pickle.dump(obj, tmp)
        path = tmp.name
    size = os.path.getsize(path) / (1024 ** 2)
    os.remove(path)
    return size


def save_confusion_matrix(y_true, y_pred, class_names: Sequence[str], title: str, path) -> None:
    """Karışıklık matrisini PNG olarak kaydeder (normalize: satır bazında oran)."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=list(range(len(class_names))), display_labels=class_names,
        normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Tahmin edilen")
    ax.set_ylabel("Gerçek")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
