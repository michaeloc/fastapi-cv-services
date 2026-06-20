import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel
import mlflow 
import glob
import os 
from dotenv import load_dotenv

load_dotenv()

SIGLIP_BASE_MODEL = "google/siglip-base-patch16-224"
PATH2CKP = "mlflow-artifacts:/1275/a6b41017a4744093a5550389ccb2eb7d/artifacts/siglip-model/siglip-model.pth"

class SiglipEmbedding():
    # General mlflow server connection information
    USER = os.getenv("MLFLOW_USER")
    PASSWORD = os.getenv('MLFLOW_PASSWORD')
    REMOTE_MLFLOW_SERVER = os.getenv('REMOTE_MLFLOW_SERVER')
    PORT = int(os.getenv('MLFLOW_PORT'))
    EXPERIMENT_NAME = "Siglip tested - features"

    def __init__(self):
        self.model = AutoModel.from_pretrained(SIGLIP_BASE_MODEL)
        self.processor = AutoProcessor.from_pretrained(SIGLIP_BASE_MODEL)
        mlflow.set_tracking_uri(uri=f'https://{self.USER}:{self.PASSWORD}@{self.REMOTE_MLFLOW_SERVER}:{self.PORT}')
        
        self.dst_path = "./siglip_model/checkpoints/"

        
        ckpt_downloaded = glob.glob(self.dst_path + "*.pth")
        print("\n\n\n", ckpt_downloaded)
        if len(ckpt_downloaded) > 0:
            print("Checkpoint downloaded", ckpt_downloaded)
            path2ckp = ckpt_downloaded[0]
            self.ckp = torch.load(
                path2ckp, 
                map_location=torch.device("cpu")
                )
            print("\n\n Loading checkpoint... \n")
            self.model.load_state_dict(self.ckp["state_dict"])
            self.model.eval()
        else:
            print("Checkpoint not downloaded")
            exit()

    def _check_model_ckpt_exists(self):
        ckpt_downloaded = glob.glob(self.dst_path + "*.ckpt")
        return len(ckpt_downloaded) > 0
    
  
    def preprocess(self, img: Image.Image):
        inputs = self.processor(
            images=[img], 
            padding="max_length", 
            truncation=True, 
            return_tensors="pt"
            )

        return inputs

    async def get_embeddings(self, img: Image.Image):
        inputs = self.preprocess(img)
        image_features = self.model.get_image_features(**inputs)
        print(image_features.shape)
        vector = image_features.detach().cpu().numpy()
        return vector
    

if __name__ == "__main__":
    siglip = SiglipEmbedding()
    