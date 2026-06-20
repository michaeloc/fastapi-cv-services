from fastapi import File, UploadFile
from fastapi.routing import APIRouter
from fastapi.responses import JSONResponse

from v1.services.product_embeddings_service import ProductEmbeddings
from v1.utils.image_utils import read_image_from_file

embedding_model = ProductEmbeddings()

router = APIRouter(prefix="/productembedding")

@router.post("/")
async def compute_product_embedding(img: UploadFile = File(...)):
    """
    Endpoint to compute the product embedding from an uploaded image (.jpg, .jpeg, .png).

    This endpoint accepts an image file upload, validates the file extension,
    and returns the computed embedding vector as a list if successful.

    Args:
        img (UploadFile): The uploaded image file to be processed.

    Returns:
        JSONResponse: An error response if the file extension is invalid.
        List: The embedding vector of the image if successful.
    """

    file = img
    file_extension = file.filename.split(".")[-1]
    
    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)
    vector = await embedding_model.get_embeddings(img)

    return vector.tolist()