from v1.utils.image_utils import data_transforms_yolo
from PIL import Image
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()

class Detection():
    
    def __init__(self):        
        
        # Load model as a PyFuncModel.
        self.__model = YOLO("../data/best.pt")          
              
            
    @property
    def model(self):
        return self.__model
    
    @model.setter
    def model(self, model):
        self.__model = model
        
    def __preprocess(self, img: Image.Image):
        return data_transforms_yolo(img)

    
    def detection(self, img: Image.Image):
        
        self.__model.eval()
        result = self.__model(img)        
        coords = result[0].boxes.xyxy.flatten().cpu().numpy().tolist()
        if len(coords) == 0:
            width, height = img.size
            return {
                "rectangle": [0, 0, width, height],
                "confidence": 1.0
            }
        
        rectangle = [coords[0], coords[1],coords[2], coords[3]]
        confidence = result[0].boxes.conf.cpu().numpy()[0]

        # Crop the image using the coordinates
        return {
            "rectangle": rectangle,
            "confidence":float(confidence)
        }
