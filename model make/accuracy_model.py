import json
import spacy
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

# === 1. Load Model ===
MODEL_PATH = "./ner_rule_model"
nlp = spacy.load(MODEL_PATH)

# === 2. Load Dataset ===
DATA_PATH = "dataset_ner.jsonl"
dataset = []
with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        try:
            dataset.append(json.loads(line.strip()))
        except json.JSONDecodeError:
            print(f"⚠️ Baris JSON tidak valid: {line[:60]}...")

print(f"\n📘 Total baris dataset: {len(dataset)}")

# === 3. Label target ===
TARGET_LABELS = {"GULA", "BAHAN_BERBAHAYA"}

# === 4. Helper ===
def normalize_entities(entity_list, text):
    normalized = []
    for e in entity_list:
        if isinstance(e, list) and len(e) == 3:
            start, end, label = e
        elif isinstance(e, dict):
            start, end, label = e.get("start"), e.get("end"), e.get("label")
        else:
            continue
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            if label in TARGET_LABELS:
                normalized.append({"start": start, "end": end, "label": label})
    return normalized


def extract_true_pred(text, true_entities, nlp):
    doc = nlp(text)
    true_entities = normalize_entities(true_entities, text)

    true_spans = {(e["start"], e["end"], e["label"]) for e in true_entities}
    pred_spans = {
        (ent.start_char, ent.end_char, ent.label_)
        for ent in doc.ents
        if ent.label_ in TARGET_LABELS
    }
    return true_spans, pred_spans


# === 5. Evaluasi ===
true_labels = []
pred_labels = []
errors = []

for item in dataset:
    text = item.get("text", "")
    true_ents = item.get("entities", [])
    if true_ents is None:
        true_ents = []

    true_spans, pred_spans = extract_true_pred(text, true_ents, nlp)
    all_spans = true_spans.union(pred_spans)

    # Jika tidak ada entitas sama sekali di kedua sisi
    if not all_spans:
        true_labels.append(0)  # Tidak ada entitas sebenarnya
        pred_labels.append(0 if not pred_spans else 1)  # Kalau model salah deteksi → FP
        continue

    for span in all_spans:
        true_label = 1 if span in true_spans else 0
        pred_label = 1 if span in pred_spans else 0
        true_labels.append(true_label)
        pred_labels.append(pred_label)

        start, end, label = span
        if true_label == 1 and pred_label == 0:
            errors.append({
                "type": "Missed Entity (❌)",
                "label": label,
                "text_fragment": text[start:end],
                "context": text[max(0, start-20):min(len(text), end+20)]
            })
        elif true_label == 0 and pred_label == 1:
            errors.append({
                "type": "False Positive (🚫)",
                "label": label,
                "text_fragment": text[start:end],
                "context": text[max(0, start-20):min(len(text), end+20)]
            })

# === 6. Confusion Matrix ===
if len(true_labels) == 0:
    print("\n⚠️ Tidak ada entitas target yang bisa dievaluasi.")
else:
    cm = confusion_matrix(true_labels, pred_labels)
    if cm.shape == (2, 2):
        TN, FP, FN, TP = cm.ravel()
    else:
        TN = FP = FN = TP = 0

    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) else 0
    precision = TP / (TP + FP) if (TP + FP) else 0
    recall = TP / (TP + FN) if (TP + FN) else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) else 0

    print("\n=== HASIL EVALUASI MODEL NER (Semua Baris Termasuk Kosong) ===")
    print(f"True Positive  : {TP}")
    print(f"False Positive : {FP}")
    print(f"False Negative : {FN}")
    print(f"True Negative  : {TN}")
    print(f"--------------------------------------------")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"Accuracy  : {accuracy:.4f}")

    # === 7. Visualisasi Confusion Matrix ===
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: Non-Target", "Pred: Target"],
        yticklabels=["True: Non-Target", "True: Target"],
    )
    plt.title("Confusion Matrix - Gula & Bahan Berbahaya")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("evaluation_results_with_empty.png", dpi=300)
    plt.close()
    print("\n📊 Confusion matrix disimpan sebagai 'evaluation_results_with_empty.png'")

    # === 8. Simpan Kesalahan ===
    with open("errors_with_empty.json", "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    print(f"📝 Total kesalahan tercatat: {len(errors)} (tersimpan di errors_with_empty.json)")

