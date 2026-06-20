from fastapi import File, UploadFile, Form
from fastapi.routing import APIRouter
from fastapi.responses import JSONResponse
from typing import Any, List, Optional
from pydantic import BaseModel

from v1.utils.doc_utils import convert_pdf_to_base64
from v1.services.read_documents_service import ModelHandling


router_docs = APIRouter(prefix="/readdocuments")
modelHandling = ModelHandling()

class StandardResponse(BaseModel):
    status: int = 200
    message: str = "success"
    data: Any = Optional[List]|None


@router_docs.post('/',response_model=StandardResponse)
async def read_documents(
    file: UploadFile = File(...),
    resolution: int = Form(200)):
    """
    Endpoint to read a PDF file and extract text from it.

    Args:
        file (UploadFile): The PDF file to be read.
        resolution (int): The resolution to be used when converting the PDF to an image.

    Returns:
        StandardResponse: A response containing the extracted text if successful,
        or an error message if the file extension is not a valid PDF file or
        if there is an error in reading the PDF file.
    """
    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["pdf"]:
        return JSONResponse(
            content={"message":"File extension is not a valid PDF file."}, 
            status_code=400
            )
    file_bytes = await file.read()

    if not file_bytes or len(file_bytes) == 0:
        return JSONResponse(
            content={"message":"Empty PDF file received."}, 
            status_code=400
            )
    
    img = convert_pdf_to_base64(file_bytes, resolution)
    if img is None:
        return JSONResponse(
            content={"message":"Error in reading PDF file."}, 
            status_code=400
            )
    
    final_results = modelHandling.runAlgorithm(img=img, orig_pdf=file_bytes)
  
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])