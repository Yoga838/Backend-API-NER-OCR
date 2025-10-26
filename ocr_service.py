import requests
import os
from fastapi import UploadFile
import tempfile

# === Konfigurasi API Nanonets ===
API_KEY = "8515c633-ac46-11f0-918e-de22e76076b2"
MODEL_ID = "19e43761-6127-4a0d-a070-dfe8e07c483f"
NANONETS_URL = f"https://app.nanonets.com/api/v2/OCR/Model/{MODEL_ID}/LabelFile/"

def run_ocr(file: UploadFile):
    """
    Fungsi untuk mengirim file gambar ke API Nanonets dan mengambil hasil OCR.
    Tidak menyimpan file di server.
    """
    try:
        # Simpan sementara di memori
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(file.file.read())
            tmp_path = tmp.name

        # Kirim ke Nanonets
        with open(tmp_path, "rb") as img:
            response = requests.post(
                NANONETS_URL,
                auth=requests.auth.HTTPBasicAuth(API_KEY, ""),
                files={"file": img}
            )

        # Hapus file setelah digunakan
        os.remove(tmp_path)

        if response.status_code != 200:
            raise Exception(f"Nanonets error: {response.text}")

        data = response.json()
        raw_predictions = data.get("result", [])[0].get("prediction", [])

        # Ambil hasil OCR dengan format sederhana
        ocr_result = [
            {
                "id": item.get("id"),
                "label": item.get("label"),
                "ocr_text": item.get("ocr_text"),
            }
            for item in raw_predictions
        ]

        return ocr_result

    except Exception as e:
        raise Exception(f"Kesalahan pada OCR: {str(e)}")
