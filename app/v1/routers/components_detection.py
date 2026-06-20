from typing import Any, List, Optional
from fastapi import File, UploadFile, APIRouter, HTTPException # Adicionar HTTPException
from fastapi.responses import JSONResponse # Esta pode ser removida se usar HTTPException
from pydantic import BaseModel
from v1.services.components_detection_service import Components_Detection
from v1.utils.image_utils import read_image_from_file


class StandardResponse(BaseModel):
    status: int = 200
    message: str = "success"
    data: Any = Optional[List]|None

deteccao = Components_Detection()
router_components_detection = APIRouter(prefix="/components_detection")


@router_components_detection.post('/', response_model=StandardResponse)
async def components_detection(file: UploadFile = File(...)):
    # ... docstring ...
    
    file_extension = file.filename.split(".")[-1].lower() # Adicionar .lower() para robustez
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        # Use HTTPException para um tratamento de erro consistente e documentado pelo FastAPI
        raise HTTPException(
            status_code=400,
            detail="File extension is not a valid one. Accepted extensions are jpg, jpeg, and png."
        )
        
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    
    final_results = deteccao.classification(img)
  
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        # Se o processamento falhar, use 400 ou 500 dependendo da causa (aqui 400 é aceitável)
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])