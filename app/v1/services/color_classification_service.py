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


class ColorClassification(object):
    def __init__(self):        
        self.__model = torch.load("../data/color_classification_model/model/data/model.pth", map_location='cpu', weights_only=False)
        with open("/data/color_classification_model/label_to_idx.json", "r", encoding="utf-8") as f:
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
        answers = None
        with torch.no_grad():
            output = self.__model(image_batch)
            result = torch.max(output, 1)[1].tolist()[0]
            confidence = torch.nn.functional.softmax(output, dim=1).max().item()
        
        color = self.__id_to_label[result]

        if color == self.__id_to_label[5]: # TITÂNIO
            color = f'{self.__id_to_label[5]} or COSMETALLIC or ALU' 
        
        if color == self.__id_to_label[4]: # INOX
            color = f'{self.__id_to_label[4]} or ACO ESCOVADO or CINZA'

        if confidence <= 0.3:
            result = "unknown"
            color = "unknown"


        result = {
            'color_index':result,
            'color':color,
            'confidence':confidence,
        }
        
        return result