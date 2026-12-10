"""
Adım 4: Modellerin karşılaştırılması ve hata analizi.

Yaptıkları:
  1. results/sonuclar.json'daki tüm modelleri tek bir tabloda toplar
     (başarı + verimlilik) -> results/karsilastirma.csv
  2. Başarı (zor sınav, ortalama ± std) ve CPU hızını grafikleştirir
     -> results/karsilastirma.png
  3. Zor sınavda her modelin en çok yanlış alarm verdiği (gerçekte normal
     olup hata olarak tahmin edilen) mesaj şablonlarını listeler
     -> results/yanlis_alarm_analizi.csv

Kullanım:
    python scripts/04_compare.py
"""
import json

import _setup_path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

MODEL_ORDER = ["baseline", "distilbert", "bert"]
MODEL_LABELS = {"baseline": "TF-IDF + LR", "distilbert": "DistilBERT", "bert": "BERT"}


def build_table(results: dict) -> pd.DataFrame:
    """Her model için kolay/zor sınav başarısını ve verimlilik ölçütlerini tek satırda toplar."""
    rows = []
    for model in MODEL_ORDER:
        rnd, tpl = results.get(f"{model}_random"), results.get(f"{model}_template")
        if not (rnd or tpl):
            continue
        eff = (tpl or rnd)["verimlilik"]
        rows.append({
            "Model": MODEL_LABELS[model],
            "Kolay sınav F1": round(rnd["makro_f1_ortalama"], 4) if rnd else None,
            "Zor sınav F1 (ort.)": round(tpl["makro_f1_ortalama"], 4) if tpl else None,
            "Zor sınav F1 (std)": round(tpl["makro_f1_std"], 4) if tpl else None,
            "CPU hızı (satır/sn)": round(eff.get("satir_per_saniye_cpu", float("nan"))),
            "GPU hızı (satır/sn)": round(eff["satir_per_saniye_cuda"]) if "satir_per_saniye_cuda" in eff else None,
            "Boyut (MB)": round(eff.get("model_boyutu_mb", float("nan")), 2),
            "Parametre": eff.get("parametre_sayisi"),
        })
    return pd.DataFrame(rows)


def plot_table(table: pd.DataFrame, path) -> None:
    """Zor sınav başarısı (hata çubuklu) ve CPU hızı (log ölçek) grafikleri."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#8C8C8C", "#4C72B0", "#C44E52"][:len(table)]
    axes[0].bar(table["Model"], table["Zor sınav F1 (ort.)"],
                yerr=table["Zor sınav F1 (std)"], capsize=6, color=colors)
    axes[0].set_ylim(max(0, table["Zor sınav F1 (ort.)"].min() - 0.1), 1.0)
    axes[0].set_title("Zor sınav makro F1 (5 kat, ort. ± std)")
    axes[1].bar(table["Model"], table["CPU hızı (satır/sn)"], color=colors)
    axes[1].set_yscale("log")
    axes[1].set_title("CPU çıkarım hızı (satır/sn, log ölçek)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def false_alarm_analysis(top_n: int = 5) -> pd.DataFrame:
    """Gerçekte normal olup hata olarak tahmin edilen satırların en sık şablonları."""
    frames = []
    for model in MODEL_ORDER:
        path = config.RESULTS_DIR / f"tahminler_{model}_template.csv"
        if not path.exists():
            continue
        p = pd.read_csv(path, keep_default_na=False)
        fa = p[(p["gercek"] == config.NORMAL_FAMILY) & (p["tahmin"] != config.NORMAL_FAMILY)]
        top = (fa.groupby(["template", "tahmin"]).size().rename("adet")
                 .reset_index().sort_values("adet", ascending=False).head(top_n))
        top.insert(0, "model", MODEL_LABELS[model])
        top["toplam_yanlis_alarm"] = len(fa)
        frames.append(top)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    results = json.loads((config.RESULTS_DIR / "sonuclar.json").read_text(encoding="utf-8"))
    table = build_table(results)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)
    print("=== Model karşılaştırması ===")
    print(table.to_string(index=False))
    table.to_csv(config.RESULTS_DIR / "karsilastirma.csv", index=False)
    plot_table(table, config.RESULTS_DIR / "karsilastirma.png")

    fa = false_alarm_analysis()
    if not fa.empty:
        print("\n=== Zor sınavda en çok yanlış alarm veren normal şablonlar ===")
        print(fa.to_string(index=False))
        fa.to_csv(config.RESULTS_DIR / "yanlis_alarm_analizi.csv", index=False)
    print("\n[bilgi] Tablo, grafik ve analiz results/ klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
