from fastapi import File, UploadFile
from fastapi.routing import APIRouter
from fastapi.responses import JSONResponse

from v1.services.plate_localization_service import PlateLocalization, get_plates, get_plates_from_pilimage
from v1.utils.image_utils import read_image_from_file

model = PlateLocalization()
router = APIRouter(prefix="/alpr")


@router.post("/localization")
async def compute_plate_localization(img: UploadFile = File(...)):
    file = img
    file_extension = file.filename.split(".")[-1]

    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img = await read_image_from_file(file_bytes, file.filename)

    return model.localize(img)


@router.post("/alpr_pipeline")
async def compute_plate_detection_localization(img: UploadFile = File(...)):
    file = img
    file_extension = file.filename.split(".")[-1]

    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    print("Reading file bytes...")
    file_bytes = await file.read()
    img_pil = await read_image_from_file(file_bytes, file.filename)

    print("Running localization and cropping...")
    cropped = model.localize_and_crop(img_pil)
    
    print("Running plate recognition on cropped images...")
    response = get_plates_from_pilimage(cropped)    
    output = {
        "plates": response
    }

    return output
    

@router.post("/detection")
async def compute_plate_detection(img: UploadFile = File(...)):
    file = img
    file_extension = file.filename.split(".")[-1]

    if file_extension not in ["jpg", "jpeg", "png"]:
        return JSONResponse(
            content={"message":"File extension is not a valid one."}, 
            status_code=400
            )
    file_bytes = await file.read()
    img_pil = await read_image_from_file(file_bytes, file.filename)
    response = get_plates_from_pilimage(img_pil)

    output = {
        "plates": response
    }

    return output

