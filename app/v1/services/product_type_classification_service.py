import json
import os
import torch
import torch.nn as nn
from PIL import Image
from v1.utils.image_utils import data_transforms, pad_to_square, dino_transforms

from dotenv import load_dotenv
import mlflow
import mlflow.pytorch
import pandas as pd
import cloudpickle
from torchvision import models

torch.serialization.add_safe_globals([cloudpickle])


load_dotenv()

PRODUCT_TYPE = [
'FORNO',
 'REFRIGERADOR',
 'FREEZER',
 'PURIFICADOR',
 'LAVADORA',
 'CERVEJEIRA',
 'FOGAO',
 'LAVA LOUCAS',
 'MICRO-ONDAS',
 'BEBEDOURO',
 'AR CONDICIONADO',
 'ADEGA',
 'PROCESSADOR',
 'SECADORA',
 'LAVA E SECA'
]

class ProductTypeClassification(object):
    def __init__(self):        
        self.__model = torch.load("../data/product_type_classification_model/model/data/model.pth", map_location='cpu', weights_only=False)
        with open("/data/product_type_classification_model/label_to_idx.json", "r", encoding="utf-8") as f:
            self.__label_to_id = json.load(f)
        self.__id_to_label = {v: k for k, v in self.__label_to_id.items()}
        
           
    @property
    def model(self):
        return self.__model
    
    @model.setter
    def model(self, model):
        self.__model = model
        
    def __preprocess(self, img: Image.Image):
        return data_transforms(img)

    def classification(self, img: Image.Image):
        preprocessed_img = self.__preprocess(img)
        image_batch = preprocessed_img.unsqueeze(0)
        self.__model.eval()        
        with torch.no_grad():
            output = self.__model(image_batch)
            result = torch.max(output, 1)[1].tolist()[0]
            confidence = torch.nn.functional.softmax(output, dim=1).max().item()
        
        product_type = self.__id_to_label[result]
       
        if confidence <= 0.3:
            result = "unknown"
            product_type = "unknown"

        result = {
            'product_type_index':result,
            'product_type':product_type,
            'confidence':confidence,
        }

        return result