"""
Veri yükleme modülü.

Görevleri:
  1. BGL veri setini Loghub'ın Zenodo kaydından indirmek ve bütünlüğünü
     (MD5) doğrulamak.
  2. Ham log dosyasını satır satır okuyup her satırı alanlarına ayırarak
     bir pandas DataFrame'e dönüştürmek.

BGL satır biçimi (boşlukla ayrılmış 10 alan):
  <etiket> <unix_zamanı> <tarih> <düğüm> <zaman> <düğüm> <tür> <bileşen> <seviye> <mesaj...>
Örnek:
  KERNDTLB 1118535723 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.22.03.982536
  R30-M0-N9-C:J16-U01 RAS KERNEL FATAL data TLB error interrupt
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src import config

COLUMNS = ["label", "timestamp", "date", "node", "time",
           "node_repeat", "type", "component", "level", "content"]


def _md5(path: Path, chunk_size: int = 1 << 20) -> str:
    """Bir dosyanın MD5 özetini hesaplar (indirmenin bozulmadığını doğrulamak için)."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_bgl(data_dir: Path = config.DATA_DIR) -> Path:
    """
    BGL.zip dosyasını indirir, MD5 kontrolü yapar ve BGL.log'u çıkarır.
    Dosya zaten varsa tekrar indirmez.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "BGL.log"
    if log_path.exists():
        print(f"[bilgi] {log_path} zaten mevcut, indirme atlandı.")
        return log_path

    zip_path = data_dir / "BGL.zip"
    if not zip_path.exists():
        print("[bilgi] BGL.zip indiriliyor (~58 MB)...")
        # Zenodo, varsayılan "python-requests" kimliğiyle gelen istekleri bazen
        # 403 (Forbidden) ile reddediyor; tarayıcı benzeri bir kimlik gönderiyoruz.
        headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                                 "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}
        with requests.get(config.BGL_URL, stream=True, timeout=60, headers=headers) as r:
            if r.status_code == 403:
                raise RuntimeError(
                    "Zenodo indirmeyi reddetti (403). BGL.zip dosyasını tarayıcıdan "
                    f"{config.BGL_URL} adresinden indirip {zip_path} konumuna koyun, "
                    "sonra bu betiği tekrar çalıştırın."
                )
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(zip_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))

    checksum = _md5(zip_path)
    if checksum != config.BGL_ZIP_MD5:
        # Bozuk veya yarım inmiş dosya bir sonraki denemeyi engellemesin diye silinir.
        zip_path.unlink()
        raise ValueError(f"MD5 uyuşmuyor ({checksum}); bozuk dosya silindi, betiği tekrar çalıştırın.")
    print("[bilgi] MD5 doğrulandı.")

    with zipfile.ZipFile(zip_path) as zf:
        member = next(m for m in zf.namelist() if m.endswith("BGL.log"))
        with zf.open(member) as src, open(log_path, "wb") as dst:
            dst.write(src.read())
    print(f"[bilgi] {log_path} çıkarıldı.")
    return log_path


def load_bgl(path: Path = config.RAW_LOG_PATH, max_lines: int | None = None) -> tuple[pd.DataFrame, int]:
    """
    Ham BGL dosyasını okuyup DataFrame döndürür.

    Eksik/bozuk veri yönetimi: 10 alandan az alana sahip satırlar ya da
    mesaj alanı boş olan satırlar eksik veri kabul edilir ve atılır.
    Atılan satır sayısı ikinci dönüş değeri olarak raporlanır.

    Parametreler:
        path: BGL.log dosyasının yolu
        max_lines: Hızlı deneme için okunacak en fazla satır (None = hepsi)
    """
    rows, dropped = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(tqdm(f, desc="Satırlar okunuyor", unit=" satır")):
            if max_lines is not None and i >= max_lines:
                break
            parts = line.rstrip("\n").split(" ", 9)
            if len(parts) < 10 or not parts[9].strip():
                dropped += 1
                continue
            rows.append(parts)
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df, dropped
