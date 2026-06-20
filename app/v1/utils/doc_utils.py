from io import BytesIO
import base64
import pdfplumber
from fastapi import HTTPException


def pil_image_to_base64(image, format="PNG"):
    try:
        buffered = BytesIO()
        image.save(buffered, format=format)
        buffered.seek(0)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image conversion error: {str(e)}")
    

def convert_pdf_to_base64(pdf_bytes, resolution):
    try:
        if resolution < 200:
            resolution = 200
        pdf_stream = BytesIO(pdf_bytes)
        with pdfplumber.open(pdf_stream) as pdf:
            if len(pdf.pages) == 0:
                return None
            
            page = pdf.pages[0]
            img = page.to_image(resolution=resolution)
            pil_img = img.original

            return pil_image_to_base64(pil_img)
    except pdfplumber.pdfminer.pdfdocument.PDFSyntaxError:
        raise HTTPException(status_code=400, detail="Invalid or corrupted PDF format.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF processing error: {str(e)}")