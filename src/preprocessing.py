"""
Ön işleme modülü.

Adımlar:
  1. Etiket türetme   : Ham kategoriden (KERNDTLB vb.) hata ailesi üretilir.
  2. Maskeleme        : Sayılar, adresler gibi değişken değerler sabit
                        belirteçlerle değiştirilir. Böylece aynı mesaj kalıbı
                        (şablon) tek bir biçime indirgenir.
  3. Tekrar temizleme : Birebir aynı (etiket, mesaj) satırları tekilleştirilir;
                        her şablondan en fazla N satır tutulur.
  4. Etiket kodlama   : Sınıf adları sayısal etiketlere dönüştürülür.
  5. Bölme            : İki senaryo:
       - random   : Satır bazında, sınıf oranları korunarak (stratified) bölme.
                    Aynı şablonun farklı örnekleri hem eğitimde hem testte
                    olabilir ("kolay sınav", literatürle karşılaştırma için).
       - template : Şablon bazında bölme. Bir şablonun tüm satırları ya
                    eğitimde ya testte yer alır; model test sırasında hiç
                    görmediği mesaj kalıplarıyla karşılaşır ("zor sınav",
                    veri sızıntısını önler).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from src import config

# ---------------------------------------------------------------------------
# 1) Etiket türetme
# ---------------------------------------------------------------------------
def category_to_family(category: str) -> str:
    """Ham BGL kategorisini hata ailesine çevirir."""
    if category == config.NORMAL_LABEL:
        return config.NORMAL_FAMILY
    for prefix, family in config.FAMILY_PREFIXES.items():
        if category.startswith(prefix):
            return family
    return config.OTHER_FAMILY


# ---------------------------------------------------------------------------
# 2) Maskeleme
# ---------------------------------------------------------------------------
# Sıra önemlidir: önce özel kalıplar (IP, düğüm adı, onaltılık sayı),
# en son genel sayılar maskelenir.
_MASK_RULES = [
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), " <IP> "),
    (re.compile(r"\bR\d{2}-M\d(?:-[A-Z0-9]+)*(?::J\d{2}-U\d{2})?\b"), " <NODE> "),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), " <HEX> "),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), " <HEX> "),
    (re.compile(r"(?:/[\w.\-]+)+/?"), " <PATH> "),
    (re.compile(r"\d+"), " <NUM> "),
]
_SPACES = re.compile(r"\s+")


def mask_message(text: str) -> str:
    """Log mesajındaki değişken değerleri belirteçlerle değiştirir."""
    for pattern, token in _MASK_RULES:
        text = pattern.sub(token, text)
    return _SPACES.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# Ana ön işleme fonksiyonu
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame,
               max_rows_per_template: int = config.MAX_ROWS_PER_TEMPLATE,
               seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, dict]:
    """
    Ham DataFrame'i modele hazır hâle getirir.

    Modele yalnızca serbest metin olan `content` alanı verilir. Bileşen
    (KERNEL/APP) ve seviye (INFO/FATAL) alanları etiketle güçlü ilişkili
    olduğundan, modelin mesajın anlamı yerine bu kısayolları ezberlemesini
    önlemek için girdiye eklenmez.

    Döndürür: (işlenmiş DataFrame, her adımda kalan satır sayılarını içeren sözlük)
    """
    stats = {"ham_satir": len(df)}

    out = pd.DataFrame({
        "category": df["label"].values,
        "text": df["content"].str.strip().values,
    })
    out["family"] = out["category"].map(category_to_family)
    out["template"] = out["text"].map(mask_message)

    # Kapsam dışı ailelerin çıkarılması (gerekçe: config.EXCLUDED_FAMILIES)
    out = out[~out["family"].isin(config.EXCLUDED_FAMILIES)]
    stats["kapsam_disi_sonrasi"] = len(out)

    # Maskeleme sonrası tamamen boş kalan mesajlar (ör. yalnızca sayıdan oluşan) atılır.
    out = out[out["template"].str.len() > 0]
    stats["bos_mesaj_sonrasi"] = len(out)

    # Birebir aynı (kategori, mesaj) çiftlerini tekilleştir.
    out = out.drop_duplicates(subset=["category", "text"])
    stats["tekrar_temizleme_sonrasi"] = len(out)

    # Her şablondan en fazla N satır tut (aynı şablonun binlerce varyasyonu
    # eğitimi domine etmesin).
    # Önce satırlar karıştırılır, sonra her gruptan ilk N satır alınır
    # (= her şablondan rastgele en fazla N örnek).
    out = (out.sample(frac=1.0, random_state=seed)
              .groupby(["category", "template"], sort=False)
              .head(max_rows_per_template)
              .reset_index(drop=True))
    stats["sablon_sinirlama_sonrasi"] = len(out)
    stats["sablon_sayisi"] = out["template"].nunique()
    return out, stats


# ---------------------------------------------------------------------------
# 4) Etiket kodlama
# ---------------------------------------------------------------------------
def encode_labels(df: pd.DataFrame, target: str = config.TARGET) -> tuple[np.ndarray, LabelEncoder]:
    """Sınıf adlarını 0..K-1 aralığında tam sayılara dönüştürür."""
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[target])
    return y, encoder


# ---------------------------------------------------------------------------
# 5) Eğitim/test bölme
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame, y: np.ndarray, strategy: str, fold: int = 0,
               n_folds: int = config.TEST_FOLDS, seed: int = config.RANDOM_SEED):
    """
    Veriyi eğitim/test indekslerine böler (test oranı ≈ 1/n_folds).

    strategy="random"   -> StratifiedKFold: satır bazında, sınıf oranları korunur.
    strategy="template" -> StratifiedGroupKFold: şablonlar grup kabul edilir;
                           aynı şablon iki kümede birden yer alamaz.
    fold                -> Kaçıncı katın test kümesi olarak kullanılacağı (0..n_folds-1).
                           Aynı tohumla aynı kat her zaman aynı bölmeyi verir; böylece
                           tüm modeller birebir aynı eğitim/test kümeleriyle karşılaştırılır.
    """
    if strategy == "random":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds = list(splitter.split(df, y))
    elif strategy == "template":
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        groups = df["template"].values
        folds = list(splitter.split(df, y, groups=groups))
    else:
        raise ValueError("strategy 'random' veya 'template' olmalı")

    train_idx, test_idx = folds[fold]
    if strategy == "template":
        # Sızıntı kontrolü: eğitim ve testte ortak şablon olmamalı.
        overlap = set(groups[train_idx]) & set(groups[test_idx])
        assert not overlap, f"Şablon sızıntısı: {len(overlap)} ortak şablon!"
    return train_idx, test_idx
