from fastapi import File, UploadFile
from fastapi.routing import APIRouter
from v1.services.sku_classification_service_depracated import SKUClassification
from v1.utils.image_utils import read_image_from_file
from typing import Any, Dict, Optional, List
from pydantic import BaseModel

ALLOWED_EXTENSIONS = ["image/jpg", "image/jpeg"]

class StandardResponse(BaseModel):
    status: int = 200
    message: str = "success"
    data: Any = Optional[List]|None

skuClsService = SKUClassification()

router_sku_classification_old = APIRouter(prefix="/sku_classification_old")

@router_sku_classification_old.post('', response_model=StandardResponse)
async def get_sku_classification(file: UploadFile = File(...)):
    """
    Endpoint to classify SKU from an uploaded image file.

    This endpoint accepts an image file upload and returns the classification result of the SKU.
    It validates the file extension to ensure it is one of the allowed types.

    Args:
        file (UploadFile): The uploaded image file to be classified.

    Returns:
        StandardResponse: A response containing the classification result if successful,
        or an error message if the file extension is invalid.
    """
    try:
        file_extension = file.filename.split(".")[-1]
        
        if file.content_type not in ALLOWED_EXTENSIONS:
            return StandardResponse(
                status=400,
                message="File extension is not a valid one.",
                data=[]    
                    )
        
        file_bytes = await file.read()
        img = await read_image_from_file(file_bytes, file.filename)
        result = skuClsService.classification(img)

        return StandardResponse(status=200, message="success", data=result)

    except Exception as e:
        return StandardResponse(status=400, message=str(e))
