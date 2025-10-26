from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import traceback

from ocr_service import run_ocr
from ner_service import run_ner

app = FastAPI(
    title="OCR + NER API",
    description="API untuk deteksi kandungan gula dan bahan berbahaya dari label gizi menggunakan OCR (Nanonets) dan NER (spaCy)",
    version="1.0"
)

@app.get("/")
def home():
    return "api ner deteksi gula dan berbahaya berhasil di "
@app.post("/process-ocr-ner")
async def process_ocr_and_ner(file: UploadFile = File(...)):
    """
    Endpoint utama untuk:
    1. Mengirim gambar ke Nanonets OCR
    2. Menjalankan NER pada hasil OCR
    3. Mengembalikan hasil deteksi dalam format JSON
    """
    try:
        # === Step 1. Jalankan OCR Nanonets ===
        ocr_result = run_ocr(file)

        if not ocr_result or not isinstance(ocr_result, list):
            raise HTTPException(status_code=400, detail="Hasil OCR tidak valid.")

        # === Step 2. Jalankan NER ===
        ner_result = run_ner(ocr_result)

        return JSONResponse(content={
            "status": "success",
            "ocr_items": len(ocr_result),
            "ner_result": ner_result
        })

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
