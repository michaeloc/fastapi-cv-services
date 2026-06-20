import os
from dotenv import load_dotenv
import mlflow
import easyocr
import torch


USER = None
PASSWORD = None
REMOTE_MLFLOW_SERVER = None
PORT = None

if os.environ.get("IS_PRODUCTION"):
    print("Running in production mode")
    USER = os.environ.get("MLFLOW_USER_B")
    PASSWORD = os.environ.get("MLFLOW_PASSWORD_B")
    REMOTE_MLFLOW_SERVER = os.environ.get("REMOTE_MLFLOW_SERVER_B")
    PORT = os.environ.get("MLFLOW_PORT_B")
else:
    print("Running in dev mode")
    load_dotenv()    
    USER = os.getenv("MLFLOW_USER")
    PASSWORD = os.getenv("MLFLOW_PASSWORD")
    REMOTE_MLFLOW_SERVER = os.getenv("REMOTE_MLFLOW_SERVER")
    PORT = os.getenv("MLFLOW_PORT")


#### Models Paths ####
RUN_ID_LOC = '25699830c56f45a7906b8f04d0778cab'
YOLO_MODEL_PATH = 'runs:/44768e4d4d1a4fa9953d3d49e1e4a427' #Yolo treinado pelo Michael
SUPERCLASS_MODEL_PATH="2345c0715d75401ab8214219e3d65371" #SKU com as classes treinados pelo Michael
XGB_MODEL_PATH = 'runs:/4b32ca0e86824e36810c6fb43c6463d5/model' #XGBoost treinado pelo Buiati
XGB_V2 = 'runs:/ca0e98ea9cd943f2903cd3f9f88eaee0/model'
RUN_ID_SKU_CLS = '953ad4b4abd54182ba46ef93a8430377'
PLATE_LOCALIZATION_RUN_ID = "c6c3fc76f362478eb5fee49a02120e90"
BBOX_DEFECT_CLASSIFICATION_RUN_ID = "f8f277b0c84848ccbdc4539096b08ac2"
COMPONENTS_DETECTION_RUN_ID = "f3afbcf3d1dc490cbbbab96170c22cce"
YOLOV8_DEFECT_LOCALIZATION_URI = "'mlflow-artifacts:/1380/2ae6d616e6c445448eb18ddc5dbd729b/artifacts/model/best.pt'"
PRODUCT_SEGMENTATION_MODEL_RUN_ID = "5dee9a9542e64e4f85adf88222655de5"
COLOR_CLASSIFICATION_RUN_ID = "3965323a537944f1b491fa89ee6b8842"
BRAND_CLASSIFICATION_RUN_ID = "87509f6e294746e69cd67ca282371e7c"
PRODUCT_TYPE_CLASSIFICATION_RUN_ID= "52289a6af1f04d2e9edaa66bb0bc2131"
COMPONENT_PART_CLASSIFICATION_ID="64640590e5b64eae89a7113b76f7bea4"


### Dataframe Paths
DF_PATH="../data/mapping_superclass.csv"

### XGBOOST CLASSIFICATION
XG_EXPERIMENT_NAME="XGB_Classification"
OBJECT_XGBOOST_RUN_ID="4b32ca0e86824e36810c6fb43c6463d5"

TRANSFORMERS_CACHE="/root/.cache/huggingface/transformers"
HF_HOME="/root/.cache/huggingface"
TORCH_HOME="/root/.cache/torch"
XDG_CACHE_HOME="/root/.cache"

# Alibaba Cloud Section
ALB_API_KEY=os.getenv("ALB_API_KEY", "")
ALB_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
ALB_VL_MODEL="qwen2.5-vl-7b-instruct"

RUN_ID_EMBEDDING = "1c95869d4adf4a0fb00b67f155bdfa1e"
EXPERIMENT_DEFECT_NAME = "defects-yolos-dataset-maio"

QUALITY_STACK = True
SKU_STACK = True
COMPONENTS_STACK = True
PLATE_MODELS = False
EMBEDDING_MODEL = False

class DownloadModels:
    def __init__(self, user: str, password: str, mlflow_server: str, port: int):
        self.user = user
        self.password = password
        self.mlflow_server = mlflow_server
        self.port = port

    def download_model(self, run_id: str, artifact_path: str, dst_path: str):
        mlflow.set_tracking_uri(
            uri=f"https://{self.user}:{self.password}@{self.mlflow_server}:{self.port}"
        )
        loaded_artifact = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=artifact_path, dst_path=dst_path
        )
    
    def download_model_by_artifact_uri(self, artifact_uri: str, dst_path: str):
        mlflow.set_tracking_uri(
            uri=f"https://{self.user}:{self.password}@{self.mlflow_server}:{self.port}"
        )
        loaded_artifact = mlflow.artifacts.download_artifacts(
            artifact_uri=artifact_uri, dst_path=dst_path
        )

    def product_localization_model(self):        
        self.download_model(RUN_ID_LOC, "best.pt", "/data")

    def sku_classification_model(self):
        """
        Downloads the SKU classification model from the MLflow server

        The model is downloaded from the MLflow server and saved to the
        `/data` directory.
        """
        self.download_model(SUPERCLASS_MODEL_PATH, "model/data/model.pth", "/data/sku_classification_180_classes_model/")
        model = torch.load(
            "/data/sku_classification_180_classes_model/model/data/model.pth",
            map_location="cpu",
            weights_only=False
        )
        torch.save(model.state_dict(), "/data/sku_classification_180_classes_model/model/data/model_state_dict.pth")
    

    def embedding_extractor(self):
        self.download_model(RUN_ID_EMBEDDING, "siglip-model/siglip-model.pth", "/data/siglip_model/checkpoints/")
    
    def defect_localization_model(self):
        #artifact_path = "checkpoints/plate_localization.pth"
        #dst_path = "/data/yolov8_defect_localization_model/"
        #mlflow.set_tracking_uri(
        #    uri=f"https://{self.user}:{self.password}@{self.mlflow_server}:{self.port}"
        #)
        #local_path = mlflow.artifacts.download_artifacts(
        #    artifact_uri=YOLOV8_DEFECT_LOCALIZATION_URI,
        #    dst_path="/data/yolov8_defect_localization_model/"
        #)

        run_id = '2ae6d616e6c445448eb18ddc5dbd729b'
        self.download_model(
            run_id=run_id, 
            artifact_path="model/best.pt", 
            dst_path="/data/yolov8_defect_localization_model/"
        )
        path2weights = "/data/yolov8_defect_localization_model/model/best.pt"
        print(
            'Arquivo baixado com sucesso:', 
            os.path.exists(path2weights)
            )
    
    def product_segmentation_model(self):
        self.download_model(
            run_id=PRODUCT_SEGMENTATION_MODEL_RUN_ID,
            artifact_path="model/unet_with_config.pth",
            dst_path="/data/product_segmentation_model/"
        )
    
    def plate_localization_model(self):
        artifact_path = "checkpoints/plate_localization.pth"
        dst_path = "/data/plate_localization_model/"
        self.download_model(PLATE_LOCALIZATION_RUN_ID, artifact_path, dst_path)

    def bbox_defect_classification(self):
        artifact_path = "checkpoints/model.pt"
        dst_path = "/data/bbox_defect_classification_model/"
        self.download_model(
            BBOX_DEFECT_CLASSIFICATION_RUN_ID, 
            artifact_path, 
            dst_path
            )      

    def color_classification_model(self):
        self.download_model(COLOR_CLASSIFICATION_RUN_ID, "model/data/model.pth", "/data/color_classification_model/")
        self.download_model(COLOR_CLASSIFICATION_RUN_ID, "label_to_idx.json", "/data/color_classification_model/")

    def brand_classification_model(self):
        self.download_model(BRAND_CLASSIFICATION_RUN_ID, "model/data/model.pth", "/data/brand_classification_model/")
        self.download_model(BRAND_CLASSIFICATION_RUN_ID, "label_to_idx.json", "/data/brand_classification_model/")
        
    def product_type_classification_model(self):
        self.download_model(PRODUCT_TYPE_CLASSIFICATION_RUN_ID, "model/data/model.pth", "/data/product_type_classification_model/")
        self.download_model(PRODUCT_TYPE_CLASSIFICATION_RUN_ID, "label_to_idx.json", "/data/product_type_classification_model/")
        
    def download_plate_recognition(self):
        reader = easyocr.Reader(['pt','en'], gpu=False)

    def components_detection_model(self):
        self.download_model(COMPONENTS_DETECTION_RUN_ID, "model/data/model.pth", "/data/components_detection_model/")

    def component_part_classification_model(self):
        print("📥 Baixando Component Part Classification Model...")
        # Baixamos a pasta 'model' (que contém 'data/')
        self.download_model(
            COMPONENT_PART_CLASSIFICATION_ID, 
            "model", 
            "/data/component_part_classification_model/"
        )    

if __name__ == "__main__":
    dm = DownloadModels(USER, PASSWORD, REMOTE_MLFLOW_SERVER, PORT)
    print("\n" + "="*50)
    print("DEBUG DE CONEXÃO MLFLOW")
    print(f"📡 Tracking URI: {REMOTE_MLFLOW_SERVER}")
    print(f"👤 Usuário:      {USER}")
    print(f"🔑 Senha (mask): {PASSWORD}")
    print(f"📂 Path Atual:   {os.getcwd()}")
    print("="*50 + "\n")

    if EMBEDDING_MODEL:
        dm.embedding_extractor()

    if QUALITY_STACK:
        print('Downloading product localization...')
        dm.product_localization_model()
        print('Downloading defect localization...')
        dm.defect_localization_model()
        print('Downloading bbox defect classification...')
        dm.bbox_defect_classification()
        print('Downloading product segmentation model...')
        dm.product_segmentation_model()

    if PLATE_MODELS:
        print('Downloading plate localization...')
        dm.plate_localization_model()
        print('Downloading plate recognition...')
        dm.download_plate_recognition()

    if SKU_STACK:
        # Load DINOv2 model to cache it locally
        print('Downloading sku classification...')
        dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        dm.sku_classification_model() 
        print('Downloading color classification...',flush=True)
        dm.color_classification_model()
        print('Downloading brand classification...',flush=True)
        dm.brand_classification_model()
        print('Downloading product type classification...')
        dm.product_type_classification_model() 
    
    if COMPONENTS_STACK:
        # Components Detection Model
        print('Downloading componenents detection model...')
        dm.components_detection_model()
        
        # Component Part Classification Model
        print('Downloading component part classification model...')
        dm.component_part_classification_model()

    print('All models downloaded successfully.', flush=True)
    