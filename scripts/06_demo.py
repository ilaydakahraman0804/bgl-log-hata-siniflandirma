"""
Adım 6: Terminal demosu (çalışan sistem).

Bir log satırı verildiğinde iki modelin tahminini yan yana gösterir:
  - TF-IDF + Lojistik Regresyon (temel model)
  - DistilBERT (önerilen hafif dil modeli)
Her model için tahmin edilen sınıf, sınıf olasılıkları ve karar süresi
(milisaniye) yazdırılır; böylece başarı-hız dengesi canlı gözlenebilir.

Önce modellerin eğitilmiş olması gerekir:
    python scripts/05_train_app_models.py

Kullanım:
    python scripts/06_demo.py --examples                 # hazır örnekleri sırayla göster
    python scripts/06_demo.py --text "data TLB error interrupt"
    python scripts/06_demo.py                            # etkileşimli: satır yaz, Enter'a bas
"""
import argparse
import time

import _setup_path  # noqa: F401
import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config

LABELS_TR = {"normal": "Normal", "cekirdek": "Çekirdek/donanım hatası", "uygulama": "Uygulama hatası"}

EXAMPLES = [
    "RAS KERNEL FATAL data TLB error interrupt",
    "instruction cache parity error corrected",
    "NFS Mount failed on bglio-18, slept 5 seconds, retrying (1)",
    "Lustre mount FAILED : bglio24 : point /p/gb1",
    "ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:44011",
    "ddr: excessive soft failures, consider replacing the card",
    "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 "
    "R02-M1-N0-C:J12-U11 RAS KERNEL INFO 0 microseconds spent in the rbs signal handler",
]


def extract_message(line: str) -> str:
    """
    Girdi tam bir BGL satırıysa (etiket, zaman, düğüm, ..., mesaj) yalnızca
    mesaj kısmını döndürür; modeller yalnızca mesaj metniyle eğitildi.
    """
    parts = line.strip().split(" ", 9)
    if len(parts) == 10 and parts[6] == "RAS":
        return parts[9]
    return line.strip()


class Classifiers:
    """İki modeli bir kez yükler, her satır için tahmin ve süre döndürür."""

    def __init__(self):
        bundle = joblib.load(config.MODELS_DIR / "app_baseline.joblib")
        self.baseline, self.classes = bundle["model"], bundle["classes"]
        bert_dir = config.MODELS_DIR / "app_distilbert"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        self.bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(self.device).eval()

    def predict_baseline(self, text: str):
        start = time.perf_counter()
        probs = self.baseline.predict_proba([text])[0]
        return probs, (time.perf_counter() - start) * 1000

    @torch.no_grad()
    def predict_distilbert(self, text: str):
        start = time.perf_counter()
        enc = self.tokenizer([text], truncation=True, max_length=config.MAX_LENGTH,
                             return_tensors="pt").to(self.device)
        probs = torch.softmax(self.bert(**enc).logits, dim=-1)[0].cpu().numpy()
        return probs, (time.perf_counter() - start) * 1000


def show(clf: Classifiers, line: str) -> None:
    """Bir log satırı için iki modelin sonucunu tablo hâlinde yazdırır."""
    text = extract_message(line)
    print("\n" + "=" * 78)
    print(f"Mesaj: {text}")
    print("-" * 78)
    print(f"{'Model':<14}{'Tahmin':<26}{'Normal':>8}{'Çekirdek':>10}{'Uygulama':>10}{'Süre':>10}")
    for name, fn in [("TF-IDF + LR", clf.predict_baseline), ("DistilBERT", clf.predict_distilbert)]:
        probs, ms = fn(text)
        p = dict(zip(clf.classes, probs))
        label = LABELS_TR[clf.classes[int(probs.argmax())]]
        print(f"{name:<14}{label:<26}{p['normal']:>8.0%}{p['cekirdek']:>10.0%}"
              f"{p['uygulama']:>10.0%}{ms:>8.1f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", help="Sınıflandırılacak tek bir log satırı")
    parser.add_argument("--examples", action="store_true", help="Hazır örnekleri göster")
    args = parser.parse_args()

    print("[bilgi] Modeller yükleniyor...")
    clf = Classifiers()
    show(clf, EXAMPLES[0])  # ilk çağrı ısınma içindir (model belleğe yerleşir)
    print("\n(Yukarıdaki ilk satır ısınma çağrısıdır; süreleri ilk çağrıda daha uzundur.)")

    if args.text:
        show(clf, args.text)
    elif args.examples:
        for line in EXAMPLES:
            show(clf, line)
    else:
        print("\nBir log satırı yazıp Enter'a basın (çıkmak için boş bırakın).")
        while True:
            line = input("\nLog satırı> ").strip()
            if not line:
                break
            show(clf, line)


if __name__ == "__main__":
    main()
