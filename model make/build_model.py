"""
NER berbasis aturan untuk mendeteksi kata/istilah GULA dan BAHAN_BERBAHAYA pada teks
Menggunakan spaCy + EntityRuler (phrase matcher, case-insensitive)

Fitur:
- Daftar istilah (multi-bahasa / sinonim) disusun dari input pengguna.
- Membuat pattern otomatis (memecah entri yang menggunakan "/" sebagai alternatif).
- Menyimpan model ke disk (ner_rule_model/) jika diinginkan.
- Fungsi `extract_entities(text)` untuk mengembalikan entitas yang terdeteksi beserta label dan offset.

Cara pakai singkat:
1) Instal dependensi: pip install spacy
2) Jalankan file ini (python ner_rule_based_gula_bahan.py) untuk contoh penggunaan.
3) Panggil fungsi `build_nlp()` untuk mendapatkan objek nlp yang sudah berisi rule-NER.

Catatan: gunakan model bahasa nyata jika ingin tokenisasi/lemmatization bahasa Indonesia lebih baik
      (mis. `spacy.blank('id')` dipakai di sini untuk menghindari ketergantungan model eksternal).
"""

from pathlib import Path
import spacy
from spacy.lang.xx import MultiLanguage

# --- Daftar istilah (salin / ubah jika perlu) ---
GULA_RAW = [
    "sukrosa",
    "gula",
    "sugar",
    "sugars",
    "corn syrup/sirup jagung",
    "sirup jagung tinggi fruktosa",
    "sirup agave",
    "gula bit",
    "blackstrap molasses/tetes tebu",
    "brown sugar",
    "buttered syrup",
    "gula tebu",
    "karamel",
    "gula kastor",
    "gula demerara",
    "confectioners/gula bubuk",
    "sirup maple",
    "sorghum",
    "raw sugar/gula mentah",
    "refiner’s syrup",
    "barley malt",
    "dekstrin",
    "dekstrosa",
    "glukosa",
    "malt syrup/sirup malt",
    "maltosa",
    "rice syrup/sirup beras",
    "fruktosa",
    "galaktosa",
    "aspartam",
    "acesulfam",
    "sukralosa",
    "sakarin",
    "siklamat",
    "neotam",
]

BAHAN_BERBAHAYA_RAW = [
    "4-methylimidazole",
    "(4-MEI)",
    "bisphenol a",
    "bpa",
    "asam fosfat",
    "natrium benzoat",
    "sodium benzoat",
    "asam sitrat",
    "potassium sorbate",
    "kalium sorbat",
]


def _expand_slash_variants(raw_list):
    """Ubah entri yang mengandung '/' menjadi beberapa alternatif.
    Contoh: "corn syrup/sirup jagung" -> ["corn syrup", "sirup jagung"]
    """
    out = []
    for item in raw_list:
        # hapus awalan/akhiran spasi
        item = item.strip()
        # jika ada tanda kurung yang mengapit seluruh string, simpan juga versi tanpa kurung
        if item.startswith("(") and item.endswith(")"):
            out.append(item)
            out.append(item[1:-1])
            continue
        if "/" in item:
            parts = [p.strip() for p in item.split("/") if p.strip()]
            out.extend(parts)
        else:
            out.append(item)
    # deduplicate while preserving order
    seen = set()
    final = []
    for s in out:
        key = s.lower()
        if key not in seen:
            seen.add(key)
            final.append(s)
    return final


def build_nlp(save_to: str | None = None):
    """Bangun pipeline spaCy dengan EntityRuler berisi pattern untuk GULA dan BAHAN_BERBAHAYA.

    Jika `save_to` diberikan, model akan disimpan di folder tersebut.
    Mengembalikan objek nlp (spacy.Language).
    """
    # gunakan bahasa netral agar tidak perlu model eksternal
    nlp = spacy.blank("xx")

    # persiapkan pattern
    gula_terms = _expand_slash_variants(GULA_RAW)
    bahaya_terms = _expand_slash_variants(BAHAN_BERBAHAYA_RAW)

    patterns = []
    for t in gula_terms:
        # abaikan string kosong
        if not t:
            continue
        patterns.append({"label": "GULA", "pattern": t})

    for t in bahaya_terms:
        if not t:
            continue
        patterns.append({"label": "BAHAN_BERBAHAYA", "pattern": t})

    # tambahkan EntityRuler dengan matching case-insensitive (LOWER)
    ruler = nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "LOWER"})
    ruler.add_patterns(patterns)

    # optional: bisa menambahkan komponen lain jika diperlukan

    if save_to:
        outdir = Path(save_to)
        outdir.mkdir(parents=True, exist_ok=True)
        nlp.to_disk(outdir)
        print(f"Model rule-based disimpan ke: {outdir.resolve()}")

    return nlp


def extract_entities(nlp, text: str):
    """Proses teks dan kembalikan list entitas (text, label_, start_char, end_char)
    Mengembalikan juga raw doc untuk kebutuhan lanjut.
    """
    doc = nlp(text)
    entities = []
    for ent in doc.ents:
        entities.append({
            "text": ent.text,
            "label": ent.label_,
            "start_char": ent.start_char,
            "end_char": ent.end_char,
        })
    return entities, doc


# --- Jika dijalankan langsung, tunjukkan contoh penggunaan ---
if __name__ == "__main__":
    # nlp = build_nlp(save_to=None)  # ubah path jika ingin menyimpan

    # contoh = (
    #     "Minuman ini mengandung sukrosa, sirup jagung, dan Aspartam. \n"
    #     "Juga ditemukan jejak Bisphenol A (BPA) dan 4-MEI pada kemasan.\n"
    #     "Bahan lain: gula mentah, gula demerara, dekstrosa, dan asam fosfat."
    # )

    # ents, doc = extract_entities(nlp, contoh)
    # print("Teks contoh:\n", contoh)
    # print("Entities found:")
    # for e in ents:
    #     print(f" - {e['text']} ({e['label']}) [{e['start_char']}:{e['end_char']}]")

    # contoh menyimpan model
    build_nlp(save_to="./ner_rule_model")
