from fastapi import File, UploadFile
from fastapi.routing import APIRouter
from fastapi.responses import JSONResponse
from typing import List
import base64
import copy
from io import BytesIO
from v1.services.sku_classification import SKUClassification


from v1.services.load_localization_model import Yolov8DefectDetection
from v1.services.load_defect_classification_model import DefectClassifier, get_quality_decider, get_quality_decider_by_product_type
from v1.services.load_product_segmentation import ProductSegmentationUNet
from v1.utils.image_utils import read_image_from_file
from v1.utils.general_utils import select_defects, create_description

model = Yolov8DefectDetection(
    path2artifact="/data/yolov8_defect_localization_model/model/best.pt"
    )
dc = DefectClassifier()
skuClsService = SKUClassification()
quality = get_quality_decider()
quality_product_type = get_quality_decider_by_product_type()

seg_model = ProductSegmentationUNet(
    path_ckp="/data/product_segmentation_model/model/unet_with_config.pth"
)

router = APIRouter(prefix="/defects")


@router.post("/localization")
async def product_defect_localizer(img: UploadFile = File(...)):
    """
    Endpoint to localize defects in a product image (.jpg, .jpeg, .png ).

    This endpoint accepts an image file upload, validates the file extension,
    and returns the localized defects if successful.

    Args:
        img (UploadFile): The uploaded image file to be processed.

    Returns:
        JSONResponse: A response containing an error message if the file
        extension is invalid.
        List[Dict]: A list of dictionaries with defect localization details
        if successful.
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

    return model.localize(img)

@router.post("/product_segmentation")
async def product_segmentation(img: UploadFile = File(...)):
    """
    Endpoint to segment a product image (.jpg, .jpeg, .png ).

    This endpoint accepts an image file upload, validates the file extension,
    and returns the segmentation.

    Args:
        img (UploadFile): The uploaded image file to be processed.

    Returns:
        JSONResponse: A response containing an error message if the file
        extension is invalid.
        Mask: An image mask with product segmentation 
        if successful.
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
    img_mask = seg_model.predict_from_image(img)

    # If img_mask is a PIL Image
    buffer = BytesIO()
    img_mask.save(buffer, format='PNG')
    mask_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

    return JSONResponse({
        'mask': f'data:image/png;base64,{mask_base64}',
        'message': 'success'
    }) 


@router.post("/classify")
async def bbox_defect_classifier(img: UploadFile = File(...)):
    """
    Endpoint to classify defects in a product image using bounding boxes.

    This endpoint accepts an image file upload, validates the file extension,
    and returns the classification details of defects if successful.

    Args:
        img (UploadFile): The uploaded image file to be classified (jpg, jpeg, png).

    Returns:
        JSONResponse: A response containing an error message if the file
        extension is invalid.
        List[Dict]: A list of dictionaries with defect classification details
        if successful.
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

    return dc.classify(img, mapping_type='count')


@router.post("/pipeline")
async def pipeline_quality(images: List[UploadFile] = File(...)):
    """
    Endpoint to perform the pipeline of defects information extraction.

    Args:
        images (List[UploadFile]): The uploaded image files to be classified (jpg, jpeg, png).
    
    Returns:
        List[Dict]: A list of dictionaries, each containing the image size, total image area,
        total defect area, number of defects, and a list of predictions for each defect.
    """

    results = []
    bbox_ratio_related2seg_sum = 0.0
    bbox_ratio_related2seg = []

    for img in images:
        file = img
        img_name = file.filename
        file_extension = file.filename.split(".")[-1]

        if file_extension not in ["jpg", "jpeg", "png"]:
            return JSONResponse(
                content={"message":"File extension is not a valid one."}, 
                status_code=400
                )
        file_bytes = await file.read()
        img = await read_image_from_file(file_bytes, file.filename)
        # defect localization
        localizations = model.localize(img)
        localizations = [(x_min, y_min, x_max, y_max) for c_id, x_min, y_min, x_max, y_max in localizations]
        # product segmentation mask
        mask = seg_model.predict_from_image(img)
        mask_sum = seg_model._sum_product_pixels_from_output(mask)
        print('Product segmentation mask - total product pixels:', mask_sum)

        # filter localizations by product segmentation mask
        print('Total of bbox before filtering by product segmentation mask:', len(localizations))
        localizations = seg_model.filter_bboxes_from_mask(
            mask, 
            localizations
            )
        print('Total of bbox after filtering by product segmentation mask:', len(localizations))
        
        # defect classification
        new_imgs = []
        predictions = []
        img_size = img.size
        img_area_total = img_size[0] * img_size[1]
        area_total_defeitos = 0
        all_defects_name = []
        bbox_area_sum = 0
        # loop for each defect localization found
        for x_min, y_min, x_max, y_max in localizations:    
            bbox = [x_min, y_min, x_max, y_max]
            new_img = img.crop(bbox)
            size = new_img.size
            area = size[0] * size[1]
            new_imgs.append(new_img)
            defect_classification = dc.classify(new_img, mapping_type='count')
            bbox_ratio = 0.0
            
            if area > 0:
                bbox_ratio = round(area / img_area_total, 4)

            output = {
                'classificação': defect_classification,
                'classificação_names': dc.from_onehot_to_labels(defect_classification),
                'localização': bbox,
                'area_defeito': area,
                'area_defeito_percent': bbox_ratio,
                'crop_size': size,
                'crop_confidence': 0.50    
            }
            predictions.append(output)
            area_total_defeitos += output['area_defeito_percent']
            bbox_area_sum += area
            all_defects_name.extend(output['classificação_names'])
        
        # computing the ratio for the current image
        defect_ratio_related2seg = 0.0
        if mask_sum > 0:
            defect_ratio_related2seg = round(bbox_area_sum / mask_sum, 4)
        bbox_ratio_related2seg.append(defect_ratio_related2seg)
        
        # incrementing the sum for all images
        bbox_ratio_related2seg_sum += defect_ratio_related2seg

        total_defects = len(predictions)
        sku_result = skuClsService.classification(img)
        major_defects = list(set(all_defects_name))
        try:
            description = create_description(major_defects, sku_result, dc.id2label[6])    
        except Exception as e:
            description = "Descrição não disponível"
            print('Erro ao criar descrição:', e)
        amassado_pos = dc.get_label_id('Amassado')
        risco_pos = dc.get_label_id('Risco')
        # summary for a single image
        answer = {
            'image_name': img_name,
            'tamanho_imagem': img.size,
            'area_total_imagem': img_area_total,
            'area_total_defeitos': area_total_defeitos,
            'quantidade_defeitos': total_defects,
            'previsões': predictions,
            'QTD_Amassados': sum([p['classificação'][amassado_pos] for p in predictions]),
            'QTD_Riscos': sum([p['classificação'][risco_pos] for p in predictions]),
            'descrição': description.capitalize()
        }
        results.append(answer)
    
    # summary for all images 
    result = {
        'sum_area_total_defeitos': sum([r['area_total_defeitos'] for r in results]),
        'sum_quantidade_defeitos': sum([r['quantidade_defeitos'] for r in results]),
        'QTD_Amassados': sum([r['QTD_Amassados'] for r in results]),
        'QTD_Riscos': sum([r['QTD_Riscos'] for r in results]),
        'details_per_image': results,
        'bbox_ratio_related2seg': bbox_ratio_related2seg,
        'bbox_ratio_related2seg_sum': bbox_ratio_related2seg_sum
    }

    result['selo_classificação_qualidade'] = quality(result)
    return result


@router.post("/pipeline_product_type_quality")
async def pipeline_quality(product_type: str, images: List[UploadFile] = File(...)):
    """
    Endpoint to perform the pipeline of defects information extraction.

    Args:
        images (List[UploadFile]): The uploaded image files to be classified (jpg, jpeg, png).
    
    Returns:
        List[Dict]: A list of dictionaries, each containing the image size, total image area,
        total defect area, number of defects, and a list of predictions for each defect.
    """

    results = []
    bbox_ratio_related2seg_sum = 0.0
    bbox_ratio_related2seg = []

    for img in images:
        file = img
        img_name = file.filename
        file_extension = file.filename.split(".")[-1]

        if file_extension not in ["jpg", "jpeg", "png"]:
            return JSONResponse(
                content={"message":"File extension is not a valid one."}, 
                status_code=400
                )
        file_bytes = await file.read()
        img = await read_image_from_file(file_bytes, file.filename)
        # defect localization
        localizations = model.localize(img)
        localizations = [(x_min, y_min, x_max, y_max) for c_id, x_min, y_min, x_max, y_max in localizations]
        # product segmentation mask
        mask = seg_model.predict_from_image(img)
        mask_sum = seg_model._sum_product_pixels_from_output(mask)
        print('Product segmentation mask - total product pixels:', mask_sum)

        # filter localizations by product segmentation mask
        print('Total of bbox before filtering by product segmentation mask:', len(localizations))
        localizations = seg_model.filter_bboxes_from_mask(
            mask, 
            localizations
            )
        print('Total of bbox after filtering by product segmentation mask:', len(localizations))
        
        # defect classification
        new_imgs = []
        predictions = []
        img_size = img.size
        img_area_total = img_size[0] * img_size[1]
        area_total_defeitos = 0
        all_defects_name = []
        bbox_area_sum = 0
        # loop for each defect localization found
        for x_min, y_min, x_max, y_max in localizations:    
            bbox = [x_min, y_min, x_max, y_max]
            new_img = img.crop(bbox)
            size = new_img.size
            area = size[0] * size[1]
            new_imgs.append(new_img)
            defect_classification = dc.classify(new_img, mapping_type='count')
            bbox_ratio = 0.0
            
            if area > 0:
                bbox_ratio = round(area / img_area_total, 4)

            output = {
                'classificação': defect_classification,
                'classificação_names': dc.from_onehot_to_labels(defect_classification),
                'localização': bbox,
                'area_defeito': area,
                'area_defeito_percent': bbox_ratio,
                'crop_size': size,
                'crop_confidence': 0.50    
            }
            predictions.append(output)
            area_total_defeitos += output['area_defeito_percent']
            bbox_area_sum += area
            all_defects_name.extend(output['classificação_names'])
        
        # computing the ratio for the current image
        defect_ratio_related2seg = 0.0
        if mask_sum > 0:
            defect_ratio_related2seg = round(bbox_area_sum / mask_sum, 4)
        bbox_ratio_related2seg.append(defect_ratio_related2seg)
        
        # incrementing the sum for all images
        bbox_ratio_related2seg_sum += defect_ratio_related2seg

        total_defects = len(predictions)
        sku_result = skuClsService.classification(img)
        major_defects = list(set(all_defects_name))
        try:
            description = create_description(major_defects, sku_result, dc.id2label[6])    
        except Exception as e:
            description = "Descrição não disponível"
            print('Erro ao criar descrição:', e)
        amassado_pos = dc.get_label_id('Amassado')
        risco_pos = dc.get_label_id('Risco')
        # summary for a single image
        answer = {
            'image_name': img_name,
            'tamanho_imagem': img.size,
            'area_total_imagem': img_area_total,
            'area_total_defeitos': area_total_defeitos,
            'quantidade_defeitos': total_defects,
            'previsões': predictions,
            'QTD_Amassados': sum([p['classificação'][amassado_pos] for p in predictions]),
            'QTD_Riscos': sum([p['classificação'][risco_pos] for p in predictions]),
            'descrição': description.capitalize()
        }
        results.append(answer)
    
    # summary for all images 
    result = {
        'sum_area_total_defeitos': sum([r['area_total_defeitos'] for r in results]),
        'sum_quantidade_defeitos': sum([r['quantidade_defeitos'] for r in results]),
        'QTD_Amassados': sum([r['QTD_Amassados'] for r in results]),
        'QTD_Riscos': sum([r['QTD_Riscos'] for r in results]),
        'details_per_image': results,
        'bbox_ratio_related2seg': bbox_ratio_related2seg,
        'bbox_ratio_related2seg_sum': bbox_ratio_related2seg_sum,
        'product_type': product_type
    }

    result['selo_classificação_qualidade'] = quality(result)
    result['selo_classificação_qualidade_by_product_type'] = quality_product_type(result)

    return result


@router.post("/classify_metadata")
async def pipeline_quality(metadata: dict):
    """
    Endpoint to perform the pipeline of defects information extraction.

    Args:
        metadata (dict): The metadata containing information about the images to be classified.
    
    Returns:
        metadata with added information about the quality classification
    """

    result = copy.deepcopy(metadata)
    result['selo_classificação_qualidade'] = quality(result)
    result['selo_classificação_qualidade_by_product_type'] = quality_product_type(result)

    return result

