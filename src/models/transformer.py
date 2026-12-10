"""
Transformer tabanlı modeller: BERT ve DistilBERT ile ince ayar (fine-tuning).

Neden bu modeller?
  - BERT, cümleyi iki yönlü okuyarak her kelimeyi bağlamıyla birlikte temsil
    eder. TF-IDF'in aksine "error corrected" ile "error" arasındaki anlam
    farkını yakalayabilir. Literatürde log analizinde en yaygın ve başarılı
    yaklaşımlardandır (SaRLog, LogFiT, LogBERT vb.).
  - DistilBERT, BERT'ten bilgi damıtma (knowledge distillation) ile elde
    edilmiş, ~%40 daha küçük ve ~%60 daha hızlı bir modeldir. Projenin temel
    sorusu, bu hafif modelin BERT'e yakın başarıyı daha düşük maliyetle
    sağlayıp sağlayamayacağıdır.

İnce ayar nedir?
  Önceden milyonlarca metinle eğitilmiş modelin üstüne küçük bir sınıflandırma
  katmanı eklenir ve tüm model, bizim etiketli log verimizle birkaç tur daha
  eğitilir. Model sıfırdan değil, dil bilgisi hazır hâlde başlar.
"""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src import config


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Tüm rastgelelik kaynaklarını sabitler (tekrar üretilebilirlik)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """GPU varsa GPU'yu, yoksa CPU'yu döndürür."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LogDataset(Dataset):
    """
    Log metinlerini ve etiketlerini PyTorch'un anlayacağı biçimde tutar.
    Tokenizer, metni modelin sözlüğündeki sayılara (token kimliklerine) çevirir.
    """

    def __init__(self, texts: list[str], labels: np.ndarray, tokenizer, max_length: int):
        self.encodings = tokenizer(texts, truncation=True, padding="max_length",
                                   max_length=max_length, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """
    Sınıf ağırlıklarını hesaplar: az örnekli sınıflar daha yüksek ağırlık alır.
    Formül, scikit-learn'deki class_weight="balanced" ile aynıdır:
        ağırlık_k = toplam_örnek / (sınıf_sayısı * k_sınıfının_örnek_sayısı)
    """
    counts = np.bincount(y, minlength=n_classes)
    return torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float)


def train_transformer(model_key: str, X_train: list[str], y_train: np.ndarray,
                      n_classes: int, epochs: int = config.EPOCHS):
    """
    Seçilen transformer modelini eğitim verisiyle ince ayarlar.

    Döndürür: (model, tokenizer, epoch başına ortalama kayıp listesi)
    """
    set_seed()
    device = get_device()
    model_name = config.TRANSFORMER_MODELS[model_key]
    print(f"[bilgi] Model yükleniyor: {model_name} | Cihaz: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=n_classes)
    model.to(device)

    loader = DataLoader(LogDataset(X_train, y_train, tokenizer, config.MAX_LENGTH),
                        batch_size=config.BATCH_SIZE, shuffle=True)

    # Kayıp fonksiyonu: sınıf ağırlıklı çapraz entropi (dengesizliğe karşı)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(y_train, n_classes).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(config.WARMUP_RATIO * total_steps),
        num_training_steps=total_steps)

    # Karma hassasiyet (fp16): GPU'da eğitimi hızlandırır, bellek kullanımını azaltır
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        running = 0.0
        for batch in tqdm(loader, desc=f"Epoch {epoch}/{epochs}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
                loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
        history.append(running / len(loader))
        print(f"  Epoch {epoch} ortalama kayıp: {history[-1]:.4f}")
    return model, tokenizer, history


@torch.no_grad()
def predict(model, tokenizer, texts: list[str], device: torch.device | None = None,
            batch_size: int = 128) -> np.ndarray:
    """Metin listesi için sınıf tahminlerini döndürür."""
    device = device or next(model.parameters()).device
    model.eval()
    preds = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], truncation=True, padding=True,
                        max_length=config.MAX_LENGTH, return_tensors="pt").to(device)
        preds.append(model(**enc).logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds)


def model_size_mb(model) -> float:
    """Modelin parametrelerinin bellekteki boyutu (MB)."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)


def count_parameters(model) -> int:
    """Modeldeki toplam parametre sayısı."""
    return sum(p.numel() for p in model.parameters())
