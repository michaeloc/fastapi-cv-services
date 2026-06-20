from typing import Any, List, Optional
from fastapi import File, UploadFile, APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from v1.utils.image_utils import read_image_from_file
from v1.services.detection_service import Detection


class StandardResponse(BaseModel):
    status: int = 200
    message: str = "success"
    data: Any = Optional[List]|None

deteccao = Detection()
router_detection = APIRouter(prefix="/detection")

class StandardResponse(BaseModel):
    status: int = 200
    message: str = "success"
    data: Any = Optional[List]|None


@router_detection.post('/', response_model=StandardResponse)
async def object_detection(file: UploadFile = File(...)):
    """
    Endpoint to detect objects in an image (jpg, jpeg, png).

    This endpoint accepts an image file upload, validates the file extension,
    and returns the detected objects if successful.

    Args:
        file (UploadFile): The uploaded image file to be processed.

    Returns:
        JSONResponse: A response containing the detected objects if successful,
        or an error message if the file extension is invalid.
    """
    
    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    
    final_results = deteccao.detection(img)
  
    if final_results is not None:
        return StandardResponse(status=200, message="success", data=final_results)
    else:
        return StandardResponse(status=400, message='Erro ao processar a imagem', data=[])
    
