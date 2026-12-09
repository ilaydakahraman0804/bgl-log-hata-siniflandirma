"""
Adım 0: BGL veri setini indirir ve doğrular.

Kullanım:
    python scripts/00_download_data.py
"""
import _setup_path  # noqa: F401
from src.data_loading import download_bgl

if __name__ == "__main__":
    download_bgl()
