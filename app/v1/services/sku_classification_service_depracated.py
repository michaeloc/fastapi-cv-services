import os
import torch
import torch.nn as nn
from v1.utils.image_utils import data_transforms, pad_to_square, dino_transforms
from PIL import Image
from dotenv import load_dotenv
import mlflow
import mlflow.pytorch
import pandas as pd
# from v1.services.detection_service import Detection
import cloudpickle
import ast
from v1.utils.auxiliary_constants import MAPPING_SKUS
torch.serialization.add_safe_globals([cloudpickle])


load_dotenv()

# DF_190 = os.getenv("DF_PATH_190")

# deteccao = Detection()

dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

class DinoVisionTransformerClassifier(nn.Module):
    def __init__(self):
        super(DinoVisionTransformerClassifier, self).__init__()
        self.transformer = dinov2_vits14
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, 126)

    def forward(self, x):
        x = self.transformer(x)
        x = self.transformer.norm(x)
        features = torch.relu(self.fc1(x))
        x = self.fc2(features)
        return x, features


class SKUClassification(object):
    def __init__(self):        
                
        self.__model = DinoVisionTransformerClassifier()
        state_dict = torch.load("../data/sku_classification_126_classes_model/model/data/model_state_dict.pth", map_location='cpu')
        self.__model.load_state_dict(state_dict)
        
    
    @property
    def model(self):
        return self.__model
    
    @model.setter
    def model(self, model):
        self.__model = model
        
    def __preprocess(self, img: Image.Image):
        return dino_transforms(img)

    def classification(self, img: Image.Image):
        preprocessed_img = self.__preprocess(img)
        
        image_batch = preprocessed_img.unsqueeze(0)
        self.__model.eval()
        answers = None
                
        with torch.no_grad():
            out, _ = self.__model(image_batch)
            answers = torch.max(out, 1)[1].tolist()[0]
        
              
        class_maps = ['0', '1', '10', '100', '101', '102', 
                      '103', '104', '105', '106', '107', '108', 
                      '109', '11', '110', '111', '112', '113', 
                      '114', '115', '116', '117', '118', '119', 
                      '12', '120', '121', '122', '123', '124', 
                      '125', '13', '14', '15', '16', '17', 
                      '18', '19', '2', '20', '21', '22', 
                      '23', '24', '25', '26', '27', '28', 
                      '29', '3', '30', '31', '32', '33', '34', 
                      '35', '36', '37', '38', '39', '4', '40', 
                      '41', '42', '43', '44', '45', '46', '47', 
                      '48', '49', '5', '50', '51', '52', '53', 
                      '54', '55', '56', '57', '58', '59', '6', 
                      '60', '61', '62', '63', '64', '65', '66', '67',
                        '68', '69', '7', '70', '71', '72', '73', '74', 
                        '75', '76', '77', '78', '79', '8', '80', '81', 
                        '82', '83', '84', '85', '86', '87', '88', '89', 
                        '9', '90', '91', '92', '93', '94', '95', '96', 
                        '97', '98', '99']

        
        # df = pd.read_csv(DF_190)
        
        label = int(class_maps[answers])
        
        df = MAPPING_SKUS[label]
        
        result = {
            'super_class':label,
            'skus':df['SKU'],
            'marca':ast.literal_eval(df['MARCA'])[0],
            'tipo_produto':ast.literal_eval(df['TIPO_PRODUTO'])[0],
            'departamento':ast.literal_eval(df['DEPARTAMENTO'])[0],
            'cor':ast.literal_eval(df['COR'])[0]            
        }
        
        return result
# class SKUClassification(object):
    
#     def __init__(self):        
                
#         self.__model = torch.load("../data/sku_classification_model/model/data/model.pth", map_location='cpu', weights_only=False)
              
            
#     @property
#     def model(self):
#         return self.__model
    
#     @model.setter
#     def model(self, model):
#         self.__model = model
        
#     def __preprocess(self, img: Image.Image):
#         return data_transforms(img)

#     def classification(self, img: Image.Image):
        
#         # First phase: detection
#         bounding_box = deteccao.detection(img)        

#         # Second phase: cropping        
#         rectangle = bounding_box['rectangle']
#         confidence = bounding_box['confidence']
        
#         if len(rectangle)>0:
#             print('Cropped image with success',flush=True)
#                         # crop
#             crop = img.crop(rectangle)

#             # pad to square
#             padded_crop = pad_to_square(crop)

#             # resize correctly for classification
#             img_resized = padded_crop.resize((512, 512))
            
#         else:
#             print('Cropped image without success',flush=True)
#             padded_crop = pad_to_square(img)
#             img_resized = img.resize((512, 512))

#         preprocessed_img = self.__preprocess(img_resized)
#         image_batch = preprocessed_img.unsqueeze(0)
#         self.__model.eval()
#         answers = None
#         with torch.no_grad():
#             output = self.__model(image_batch)
#             answers = torch.max(output, 1)[1].tolist()[0]
        
#         print('answers', answers)
        
#         class_maps = ['0', '1', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '2', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '3', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '4', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '5', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59', '6', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '7', '8', '9']
        
#         df = pd.read_csv(DF)

#         label = int(class_maps[answers])
        
#         df = df[df['new_label']==label]

#         result = {
#             'super_class':label,
#             'marca':df.MARCA.values[0],
#             'tipo_produto':df.TIPO_PRODUTO.values[0],
#             'departamento':df.DEPARTAMENTO.values[0],
#             'cor':df.COR.values[0],
#             'bounding-box-confidence':confidence,
#             'bounding-box':rectangle
#         }
        
#         return result

       



