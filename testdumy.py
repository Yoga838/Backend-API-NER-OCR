from main import run_ner  # atau sesuaikan dengan nama file kamu
import json

# === Contoh dummy test data ===
# Data ini mensimulasikan hasil OCR dari label nilai gizi minuman kemasan
# yang mengandung bahan pengawet natrium benzoat
test_ocr_data = [
    {"label": "Komposisi", "ocr_text": "Air, Gula, Asam Sitrat, Natrium_Benzoat, Perisa Alami"},
    {"label": "Gula", "ocr_text": "12g"},
    {"label": "Bahan pengawet", "ocr_text": "Natrium_Benzoat 0.1%"},
]

# === Jalankan NER ===
print("\n=== 🔍 HASIL DETEKSI MODEL ===")
try:
    result = run_ner(test_ocr_data)
    print(json.dumps(result, indent=2, ensure_ascii=False))
except Exception as e:
    print("❌ Terjadi error saat menjalankan model:")
    print(e)
