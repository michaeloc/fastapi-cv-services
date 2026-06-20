from fastapi import APIRouter

READ_DOCUMENTS_ROUTER = False
COMPONENTS_DETECTION_ROUTER = False
PLATE_LOCALIZATION_ROUTER = False

QUALITY_ROUTER = True
DETECTION_ROUTER = True
SKU_CLASSIFICATION_ROUTER = True
COMPONENT_PART_CLASSIFICATION_ROUTER = True
XGB_CLASSIFICATION_ROUTER = True
TEST_PLAN_ROUTER = True

class IncludeAPIRouter(object):

    def __new__(cls):       
        router = APIRouter()
        if QUALITY_ROUTER:
            print("Including quality endpoint".upper())
            from v1.routers.defect_localization import router as router_defect_localization
            router.include_router(router_defect_localization, prefix='/api/v1', tags=['quality'])
        
        if DETECTION_ROUTER:
            from v1.routers.detection import router_detection
            router.include_router(router_detection, prefix='/api/v1', tags=['detection'])

        if SKU_CLASSIFICATION_ROUTER:
            print("Including sku_classification_".upper())
            from v1.routers.sku_classification import router as router_sku_classification
            router.include_router(router_sku_classification, prefix='/api/v1', tags=['sku_classification']) 

        
        if READ_DOCUMENTS_ROUTER:
            print("Including read documents NFs endpoint")
            from v1.routers.read_documents import router_docs
            router.include_router(router_docs, prefix='/api/v1', tags=['read documents (NFs)'])

        if COMPONENTS_DETECTION_ROUTER:
            print('Including components detection endpoint'.upper())
            from v1.routers.components_detection import router_components_detection
            router.include_router(router_components_detection, prefix='/api/v1', tags=['components detection'])

        if PLATE_LOCALIZATION_ROUTER:
            print("Including plate localization endpoint".upper())
            from v1.routers.plate_localization import router as router_plate_localization
            router.include_router(router_plate_localization, prefix='/api/v1', tags=['plate localization'])

        if QUALITY_ROUTER:
            print("Including quality endpoint".upper())
            from v1.routers.defect_localization import router as router_defect_localization
            router.include_router(router_defect_localization, prefix='/api/v1', tags=['quality'])

        if COMPONENT_PART_CLASSIFICATION_ROUTER:
            print('Including component part classification endpoint'.upper())
            from v1.routers.component_part import router as router_component_part
            router.include_router(router_component_part, prefix='/api/v1', tags=['component part classification'])

        if TEST_PLAN_ROUTER:
            print("Including test plan endpoint".upper())
            from v1.routers.test_plan import router_test_plan
            router.include_router(router_test_plan, prefix='/api/v1', tags=['test plan'])

        
        return router
    
    
