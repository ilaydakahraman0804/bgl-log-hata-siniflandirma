"""
Adım 1: Keşifsel veri analizi (EDA) ve ön işleme.

Yaptıkları:
  - Ham BGL dosyasını okur, eksik/bozuk satırları sayar.
  - Kategori ve aile dağılımlarını, şablon sayılarını raporlar.
  - Ön işlemeyi uygular ve sonucu data/bgl_processed.csv olarak kaydeder.
  - Özet istatistikleri results/eda_ozet.json, grafikleri results/ altına yazar.

Kullanım:
    python scripts/01_eda.py                     # tüm veri
    python scripts/01_eda.py --max-lines 200000  # hızlı deneme
    python scripts/01_eda.py --log data/BGL_2k.log
"""
import argparse
import json
from pathlib import Path

import _setup_path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.data_loading import load_bgl
from src.preprocessing import category_to_family, mask_message, preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=config.RAW_LOG_PATH)
    parser.add_argument("--max-lines", type=int, default=None)
    args = parser.parse_args()
    config.RESULTS_DIR.mkdir(exist_ok=True)

    # --- Ham veri ---------------------------------------------------------
    raw, dropped = load_bgl(args.log, args.max_lines)
    print(f"\nOkunan satır: {len(raw):,} | Eksik/bozuk olduğu için atılan: {dropped:,}")

    raw["family"] = raw["label"].map(category_to_family)
    raw["template"] = raw["content"].map(mask_message)

    print("\n=== Ham veride aile dağılımı ===")
    print(raw["family"].value_counts().to_string())

    # Her kategori için satır sayısı ve farklı şablon sayısı
    cat_stats = (raw.groupby("label")
                    .agg(satir=("content", "size"),
                         farkli_mesaj=("content", "nunique"),
                         farkli_sablon=("template", "nunique"))
                    .sort_values("satir", ascending=False))
    cat_stats["aile"] = [category_to_family(c) for c in cat_stats.index]
    print("\n=== Kategori bazında istatistik ===")
    print(cat_stats.to_string())

    fam_templates = raw.groupby("family")["template"].nunique()
    print("\n=== Aile bazında farklı şablon sayısı ===")
    print(fam_templates.to_string())

    # --- Ön işleme ------------------------------------------------------------
    processed, stats = preprocess(raw)
    stats["atilan_bozuk_satir"] = dropped
    print("\n=== Ön işleme adımları ===")
    for k, v in stats.items():
        print(f"{k:28s}: {v:,}")
    print("\n=== Ön işleme sonrası aile dağılımı ===")
    print(processed["family"].value_counts().to_string())

    processed.to_csv(config.PROCESSED_PATH, index=False)
    print(f"\n[bilgi] İşlenmiş veri kaydedildi: {config.PROCESSED_PATH}")

    # --- Kayıt ----------------------------------------------------------------
    summary = {
        "on_isleme": stats,
        "ham_aile_dagilimi": raw["family"].value_counts().to_dict(),
        "islenmis_aile_dagilimi": processed["family"].value_counts().to_dict(),
        "aile_sablon_sayisi": fam_templates.to_dict(),
    }
    with open(config.RESULTS_DIR / "eda_ozet.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    cat_stats.to_csv(config.RESULTS_DIR / "eda_kategori_istatistik.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    raw["family"].value_counts().plot.bar(ax=axes[0], logy=True, color="#4C72B0")
    axes[0].set_title("Ham veri: aile dağılımı (log ölçek)")
    processed["family"].value_counts().plot.bar(ax=axes[1], logy=True, color="#55A868")
    axes[1].set_title("Ön işleme sonrası (log ölçek)")
    for ax in axes:
        ax.set_ylabel("Satır sayısı")
        ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "eda_aile_dagilimi.png", dpi=150)
    print("[bilgi] Özet ve grafikler results/ klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
