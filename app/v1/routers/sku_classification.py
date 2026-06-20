import time
from urllib import request
from v1.services.sku_classification import SKUClassification
from v1.services.color_classification_service import ColorClassification
from v1.services.brand_classification_service import BrandClassification
from v1.services.product_type_classification_service import ProductTypeClassification
from fastapi import File, UploadFile
from fastapi.routing import APIRouter
from v1.utils.image_utils import read_image_from_file
from typing import Any, Dict, Optional, List
from pydantic import BaseModel
from fastapi.responses import JSONResponse

NOT_ALLOWED_EXTENSIONS = ["image/jpg", "image/jpeg", "image/png"]

class StandardResponse(BaseModel):
    status: int = 200
    message: str = "success"
    data: Any = Optional[List]|None

skuClsService = SKUClassification()
colorClsService = ColorClassification()
brandClsService = BrandClassification()
productTypeCLSService = ProductTypeClassification()

router = APIRouter(prefix="/skuclassification/pipeline")

@router.post('/', response_model=StandardResponse)
async def get_sku_classification(file: UploadFile = File(...)):
    """
    Endpoint to classify SKU from an uploaded image file.

    This endpoint accepts an embedding vector uploaded and returns the classification result of the SKU.

    Args:
        file (UploadFile): The uploaded image file to be classified (.jpg, .jpeg)

    Returns:
        status (int): The status code of the response.
        message (str): The message of the response. 
        data (Any): The data of the response.
    """

    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    start = time.time()
    final_results = skuClsService.classification(img)
    
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])

@router.post('/sku', response_model=StandardResponse)
async def get_sku_classification(file: UploadFile = File(...)):
    """
    Endpoint to classify SKU from an uploaded image file.

    This endpoint accepts an embedding vector uploaded and returns the classification result of the SKU.

    Args:
        file (UploadFile): The uploaded image file to be classified (.jpg, .jpeg)

    Returns:
        status (int): The status code of the response.
        message (str): The message of the response. 
        data (Any): The data of the response.
    """

    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    start = time.time()
    final_results = skuClsService.classification_only_sku(img)
    
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])

@router.post('/extended', response_model=StandardResponse)
async def get_sku_classification(file: UploadFile = File(...)):
    """
    Endpoint to classify SKU from an uploaded image file.

    This endpoint accepts an embedding vector uploaded and returns the classification result of the SKU.

    Args:
        file (UploadFile): The uploaded image file to be classified (.jpg, .jpeg)

    Returns:
        status (int): The status code of the response.
        message (str): The message of the response. 
        data (Any): The data of the response.
    """

    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    start = time.time()
    final_results = skuClsService.classification(img, top_k=2)
    
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])


@router.post('/color', response_model=StandardResponse)
async def get_color_classification(file: UploadFile = File(...)):
    """
    Endpoint to classify product color from an uploaded image file.

    This endpoint accepts an embedding vector uploaded and returns the classification result of the SKU.

    Args:
        file (UploadFile): The uploaded image file to be classified (.jpg, .jpeg)

    Returns:
        status (int): The status code of the response.
        message (str): The message of the response. 
        data (Any): The data of the response.
    """

    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    start = time.time()
    final_results = colorClsService.classification(img)
    
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])

@router.post('/brand', response_model=StandardResponse)
async def get_brand_classification(file: UploadFile = File(...)):
    """
    Endpoint to classify product brand from an uploaded image file.

    This endpoint accepts an embedding vector uploaded and returns the classification result of the SKU.

    Args:
        file (UploadFile): The uploaded image file to be classified (.jpg, .jpeg)

    Returns:
        status (int): The status code of the response.
        message (str): The message of the response. 
        data (Any): The data of the response.
    """

    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    start = time.time()
    final_results = brandClsService.classification(img)
    
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])


@router.post('/product_type', response_model=StandardResponse)
async def get_type_product_classification(file: UploadFile = File(...)):
    """
    Endpoint to classify product type from an uploaded image file.

    This endpoint accepts an embedding vector uploaded and returns the classification result of the SKU.

    Args:
        file (UploadFile): The uploaded image file to be classified (.jpg, .jpeg)

    Returns:
        status (int): The status code of the response.
        message (str): The message of the response. 
        data (Any): The data of the response.
    """

    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    start = time.time()
    final_results = productTypeCLSService.classification(img)
    
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])
