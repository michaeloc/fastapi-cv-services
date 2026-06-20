import os
import pytorch_lightning as pl
import torch
import yaml

from PIL import Image
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning import Trainer
from transformers import DetrConfig, AutoModelForObjectDetection
from transformers import AutoModelForObjectDetection, AutoImageProcessor

from v1.utils.models_utils import Detr

import numpy as np
import cv2
import re
import os
import easyocr

os.environ['KMP_DUPLICATE_LIB_OK']='True'

PATTERN = '[A-Z]{3}[0-9][0-9A-Z][0-9]{2}'
PATH2CKP = "/data/plate_localization_model/checkpoints/plate_localization.pth"
reader = easyocr.Reader(['pt','en'], gpu=False)
print("reader:", reader)

def get_plates(contents):
    print("Extracting PLATE patterns.")
    nparr = np.fromstring(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    global reader
    
    print("Reading text from image...")
    result = reader.readtext(img)
    print("Text read from image:", result)
    response = []
    
    for items in result:
        if  re.match(PATTERN,items[1]):
            response.apend({'placa':items[1], 'prob':items[2]})
            break
        elif len(items[1]) > 5:
            response.append({'placa':items[1], 'prob':items[2]})

    return response

def get_plates_from_pilimage(img):
    img_array = np.array(img)

    global reader
    print("Reading text from image...")

    result = reader.readtext(img_array)

    response = []
    
    for items in result:
        if  re.match(PATTERN,items[1]):
            response.apend({'placa':items[1],'prob':items[2]})
            break
        elif len(items[1]) > 5:
            response.append({'placa':items[1],'prob':items[2]})

    return response


class PlateLocalization(object):

    def __init__(self):
        self.model = Detr(lr=0.0, weight_decay=0.0, num_labels=2)
        self.ckp = torch.load(PATH2CKP, map_location=torch.device("cpu"))
        self.model.load_state_dict(self.ckp)
        self.model_base = "hustvl/yolos-small"
        self.preprocessor = AutoImageProcessor.from_pretrained(
            self.model_base, 
            size=224, 
            max_size=864
            )

    def localize(self, img: Image.Image):
        encoding = self.preprocessor(images=img, return_tensors="pt")
        output = self.model(encoding["pixel_values"])
        print("output keys", output.keys())
        target_sizes = torch.tensor([img.size[::-1]])
        print("target_sizes", target_sizes)

        results = self.preprocessor.post_process_object_detection(output, threshold=0.40, target_sizes=target_sizes)[0]
        outputs = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            box = [round(i, 2) for i in box.tolist()]
            label_name = self.model.model.config.id2label[label.item()]
            confidence = score.item()
            print(
                f"Detected {self.model.model.config.id2label[label.item()]} with confidence ",
                f"{round(score.item(), 3)} at location {box}"
            )
            shape = [int(v) for v in box]
            outputs.append({"shape":shape, "label":label_name, "confidence":confidence})
        return outputs
    
    def localize_and_crop(self, img:Image.Image):
        outputs = self.localize(img)
        if len(outputs) > 0:
            shape = outputs[0]["shape"]
            left, top, right, bottom = shape
            cropped_img = img.crop((left, top, right, bottom))
    
            return cropped_img
        else:
            return img