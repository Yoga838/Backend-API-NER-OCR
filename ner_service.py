import spacy
import traceback
import re

SPACY_MODEL_PATH = "./model/ner_rule_model"

try:
    nlp = spacy.load(SPACY_MODEL_PATH)
    print(f"✅ spaCy model loaded from '{SPACY_MODEL_PATH}'")
except Exception:
    print("❌ Gagal memuat model spaCy:")
    traceback.print_exc()
    nlp = None

DAILY_SUGAR_LIMIT = 50  # gram

GULA_RAW = [
    "sukrosa", "gula", "sugar", "sugars", "corn syrup/sirup jagung", 
    "sirup jagung tinggi fruktosa", "sirup agave", "gula bit", 
    "blackstrap molasses/tetes tebu", "brown sugar", "buttered syrup",
    "gula tebu", "karamel", "gula kastor", "gula demerara", 
    "confectioners/gula bubuk", "sirup maple", "sorghum", 
    "raw sugar/gula mentah", "refiner’s syrup", "barley malt", 
    "dekstrin", "dekstrosa", "glukosa", "malt syrup/sirup malt", 
    "maltosa", "rice syrup/sirup beras", "fruktosa", "galaktosa", 
    "aspartam", "acesulfam", "sukralosa", "sakarin", "siklamat", "neotam",
]

BAHAN_BERBAHAYA_RAW = [
    "4-methylimidazole", "(4-MEI)", "bisphenol a", "bpa", 
    "asam fosfat", "natrium benzoat", "sodium benzoat", 
    "asam sitrat", "potassium sorbate", "kalium sorbat",
]

GULA_IMPACT = {
    g.lower(): "Konsumsi berlebih dapat memicu obesitas, diabetes, dan gangguan metabolik."
    for g in GULA_RAW
}

BAHAN_BERBAHAYA_IMPACT = {
    "4-methylimidazole": "Bersifat karsinogenik jika terpapar jangka panjang.",
    "(4-mei)": "Efek sama seperti 4-methylimidazole; berisiko kanker pada hewan percobaan.",
    "bisphenol a": "Mengganggu hormon, memengaruhi sistem reproduksi dan perkembangan anak.",
    "bpa": "Sinonim bisphenol A; efek sama, berpotensi endokrin disruptor.",
    "asam fosfat": "Konsumsi berlebih dapat menurunkan kepadatan tulang dan memengaruhi ginjal.",
    "natrium benzoat": "Dalam kondisi tertentu dapat membentuk benzena bersifat karsinogenik.",
    "sodium benzoat": "Efek sama seperti natrium benzoat; berlebihan dapat memicu reaksi alergi.",
    "asam sitrat": "Umumnya aman, konsumsi berlebih dapat menyebabkan iritasi lambung.",
    "potassium sorbate": "Pengawet; aman dalam dosis wajar, konsumsi tinggi dapat menimbulkan iritasi.",
    "kalium sorbat": "Sinonim potassium sorbate; efek sama."
}

IMPACT_MAP = {**GULA_IMPACT, **BAHAN_BERBAHAYA_IMPACT}


def convert_amount(value: str) -> str:
    """Konversi angka yang berakhiran 9 menjadi gram (misal 59 → 5 g, 129 → 12 g)."""
    if not value:
        return value
    digits = re.findall(r'\d+', value)
    if not digits:
        return value
    num_str = digits[0]
    if len(num_str) == 2 and num_str.endswith('9'):
        return f"{num_str[0]} g"
    elif len(num_str) == 3 and num_str.endswith('9'):
        return f"{num_str[:2]} g"
    else:
        return value


def run_ner(ocr_data):
    """Jalankan NER dan hitung total gula (hanya satu nilai) + dampak bahan berbahaya."""
    if nlp is None:
        raise RuntimeError("spaCy model belum dimuat dengan benar.")
    if not ocr_data or not isinstance(ocr_data, list):
        raise ValueError("Format data OCR tidak valid (harus list of dict).")

    combined_texts = []
    for item in ocr_data:
        label = str(item.get("label", "")).strip().replace("_", " ")
        text = str(item.get("ocr_text", "")).strip()
        combined_texts.append(f"{label} {text}".strip())

    combined_text = " ".join(combined_texts)
    doc = nlp(combined_text)

    ocr_map = {
        str(item.get("label", "")).strip().replace("_", " ").lower():
        str(item.get("ocr_text", "")).strip()
        for item in ocr_data
    }

    ner_result = []
    gula_entities = []

    for ent in doc.ents:
        entity_name = ent.text.strip()
        entity_label = ent.label_.strip()
        amount = None

        for key, value in ocr_map.items():
            if key in entity_name.lower() or entity_name.lower() in key:
                amount = value
                break

        converted_amount = convert_amount(amount) if amount else "0 g"
        impact = IMPACT_MAP.get(entity_name.lower(), "Dampak tidak diketahui")

        entry = {
            "product": "test",
            "entity": entity_name,
            "label": entity_label,
            "amount": converted_amount,
            "impact": impact
        }

        # Jika entitas termasuk gula
        if entity_name.lower() in GULA_RAW:
            digits = re.findall(r'\d+', converted_amount)
            value = int(digits[0]) if digits else 0
            gula_entities.append({"entity": entity_name, "amount_g": value})

        ner_result.append(entry)

    # 🔧 Ambil hanya satu total gula (nilai terbesar)
    total_gula = 0
    if gula_entities:
        gula_entities_sorted = sorted(gula_entities, key=lambda x: x["amount_g"], reverse=True)
        total_gula = gula_entities_sorted[0]["amount_g"]  # Ambil hanya yang terbesar
        entity_names = ", ".join([g["entity"] for g in gula_entities])

        percentage_total = (total_gula / DAILY_SUGAR_LIMIT) * 100
        warning_text = (
            f"Ditemukan {len(gula_entities)} entitas gula ({entity_names}), "
            f"nilai total gula diambil {total_gula} g (tidak dijumlahkan), "
            f"yakni {percentage_total:.1f}% dari batas konsumsi gula harian (50 g)."
        )

        for entry in ner_result:
            if entry["entity"].lower() in GULA_RAW:
                entry["percentage_of_daily_limit"] = f"{percentage_total:.1f}%"
                entry["warning"] = warning_text

    return ner_result
