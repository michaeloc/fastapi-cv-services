import time
from fastapi import File, UploadFile, APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Any, Optional, List

# Imports internos
from v1.services.component_part_classifier_service import ComponentPartClassifier
from v1.utils.image_utils import read_image_from_file

# Modelo de Resposta Padrão do seu projeto
class StandardResponse(BaseModel):
    status: int = 200
    message: str = "success"
    data: Any = None 

# Instancia o serviço de peças
componentPartService = ComponentPartClassifier()

# Define o prefixo conforme seu padrão de versionamento
router = APIRouter(prefix="/componentparts/pipeline")

@router.post('/', response_model=StandardResponse)
async def get_component_part_classification(file: UploadFile = File(...)):
    """
    Endpoint to classify specific component parts from an uploaded image file.
    Uses ConvNeXt Tiny architecture with 119 SKU classes for parts.

    Args:
        file (UploadFile): The uploaded image file to be classified (.jpg, .jpeg, .png)

    Returns:
        status (int): The status code of the response.
        message (str): The message of the response. 
        data (Any): The SKU classification result and confidence.
    """

    # 1. Validação de Extensão
    file_extension = file.filename.split(".")[-1].lower()
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message": "File extension is not a valid one."}, 
            status_code=400
        )

    # 2. Leitura da Imagem usando sua utilidade
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    # 3. Inferência
    try:
        start = time.time()
        final_results = componentPartService.classification(img)
        
        if final_results is not None:
            # Retorna no formato StandardResponse
            return StandardResponse(
                status=200, 
                message="success", 
                data=final_results
            )
        else:
            return StandardResponse(
                status=400, 
                message='Erro ao processar a classificação da peça', 
                data=[]
            )
            
    except Exception as e:
        return StandardResponse(
            status=500, 
            message=f"Erro interno: {str(e)}", 
            data=[]
        )