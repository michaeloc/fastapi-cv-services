import os
import torch
import torch.nn as nn
from v1.utils.image_utils import data_transforms, pad_to_square, dino_transforms
from PIL import Image
from dotenv import load_dotenv
import pandas as pd
import cloudpickle
from v1.services.color_classification_service import ColorClassification
from v1.services.brand_classification_service import BrandClassification
from v1.services.product_type_classification_service import ProductTypeClassification
import copy


import ast
torch.serialization.add_safe_globals([cloudpickle])


colorClsService = ColorClassification()
brandClsService = BrandClassification()
productTypeCLSService = ProductTypeClassification()

class_maps = [24, 5, 6, 25, 175, 35, 30, 93, 143, 81, 97, 
                      1, 43, 105, 47, 44, 14, 163, 107, 144, 103, 139, 
                      28, 55, 83, 109, 36, 169, 121, 73, 69, 94, 210, 
                      96, 74, 99, 201, 141, 87, 150, 108, 50, 202, 32, 88, 
                      155, 70, 23, 120, 65, 123, 86, 79, 75, 176, 49, 48, 
                      101, 51, 53, 95, 100, 52, 57, 80, 11, 18, 19, 110, 
                      146, 37, 177, 179, 142, 106, 228, 134, 145, 171, 68, 
                      78, 133, 213, 178, 207, 76, 170, 140, 102, 90, 172, 64, 
                      135, 119, 31, 174, 67, 85, 63, 29, 16, 46, 56, 10, 165, 89, 
                      114, 45, 124, 161, 167, 77, 166, 84, 9, 162, 118, 8, 71, 92, 
                      2, 38, 60, 209, 72, 91, 42, 3, 59, 98, 148, 15, 66, 136, 20, 
                      104, 26, 164, 122, 27, 82, 17, 173, 13, 160, 149, 112, 
                      229, 12, 153, 58, 185, 188, 193, 184, 189, 187, 186, 190, 
                      192, 61, 168, 198, 194, 197, 199, 131, 226, 225, 111, 
                      117, 152, 154, 125, 127, 126, 159, 132, 129, 130, 128, 33, 
                      39, 21, 22, 196, 147, 151, 62, 195, 156, 221, 157, 41, 227, 224, 
                      222, 4, 183, 223, 220, 116, 0, 7, 40, 34, 191, 115, 113, 182, 206,
                        215, 203, 137, 138, 211, 214, 218, 208, 216, 181, 180, 200, 204,
                          212, 217, 205, 219, 54, 158]

load_dotenv()


dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

class DinoVisionTransformerClassifier(nn.Module):
    def __init__(self,model, num_classes):
        super(DinoVisionTransformerClassifier, self).__init__()
        self.transformer = copy.deepcopy(model)
        # self.fc1 = nn.Linear(768, 512)
        # self.fc2 = nn.Linear(512, num_classes)
        self.fc1 = nn.Linear(768, 1024)
        self.drop = nn.Dropout(p=0.3)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, num_classes)
        

    def forward(self, x):
        # x = self.transformer(x)
        # # x = self.transformer.norm(x) 
        # features = torch.relu(self.fc1(x))
        # x = self.fc2(features)
        output = self.transformer.forward_features(x)
        x = output['x_norm_clstoken']         # (B, 768)
        x = torch.relu(self.fc1(x))           # (B, 1024)
        x = self.drop(x)                      # regularization
        x = torch.relu(self.fc2(x))           # (B, 512)
        x = self.fc3(x)     
        return x


class SKUClassification(object):
    def __init__(self):        
                
        self.__model = DinoVisionTransformerClassifier(dinov2_vits14, 230)
        state_dict = torch.load("../data/sku_classification_180_classes_model/model/data/model_state_dict.pth", map_location='cpu')
        self.__model.load_state_dict(state_dict)
        self.df = pd.read_csv("../data/mapping_superclass.csv")
        
    
    @property
    def model(self):
        return self.__model
    
    @model.setter
    def model(self, model):
        self.__model = model
        
    def __preprocess(self, img: Image.Image):
        return dino_transforms(img)
    
    def _generate_return_top1(self,top2_probs, 
                        top2_indices, 
                        color_result, 
                        brand_result, 
                        product_type_result,
                        class_maps):
        
    

        label = int(class_maps[top2_indices[0]])       
   
        
        if self._is_unknown(top2_probs[0], label, brand_result, product_type_result):            
        
            result = {
                'super_class':'unknown',
                'agregated_features': self.df[self.df['SINTETIC_ID_FINAL'] == label].SINTETIC_LABEL.values[0],
                'skus':'unknown' ,
                'confidence':top2_probs[0]     
            }
        else:
            result = {
                'super_class':label,
                'agregated_features': self.df[self.df['SINTETIC_ID_FINAL'] == label].SINTETIC_LABEL.values[0],
                'skus':'unknown' if label=='unknown' else ast.literal_eval(self.df[self.df['SINTETIC_ID_FINAL'] == label]['SKU'].tolist()[0]),
                'confidence':top2_probs[0]            
            }

        print(result)

        result['color_cls'] = color_result
        result['brand_cls'] = brand_result
        result['product_type_cls'] = product_type_result
        
        return result


    def _build_sku_candidate(self, rank, index, prob, class_maps):
        """Monta um candidato de SKU sem os classificadores auxiliares."""
        label = int(class_maps[index])
        row   = self.df[self.df['SINTETIC_ID_FINAL'] == label]        
        return {
            'rank':               rank,
            'super_class':        label,
            'agregated_features': row['SINTETIC_LABEL'].values[0],
            'skus':               ast.literal_eval(row['SKU'].tolist()[0]),
            'confidence':         float(prob),
        }

    def _is_unknown(self, prob, label, brand_result, product_type_result):
        """Regra de negócio: decide se o candidato deve ser marcado como unknown."""
        if prob <= 0.15:
            return True
        brand_mismatch = self.df[self.df['SINTETIC_ID_FINAL'] == label].MARCA.values[0] != brand_result['brand']
        type_mismatch  = self.df[self.df['SINTETIC_ID_FINAL'] == label].TIPO_PRODUTO.values[0] != product_type_result['product_type']
        return brand_mismatch and type_mismatch

    def _resolve_candidate(self, index, prob, color_result, brand_result, product_type_result, class_maps):
        """Resolve um único candidato (top1 ou top2) para o formato de resposta."""
        label = int(class_maps[index])
        row   = self.df[self.df['SINTETIC_ID_FINAL'] == label]        

        return self._build_result(label, row, prob, color_result, brand_result, product_type_result)

    def _generate_return(self, top2_probs, top2_indices,
                    color_result, brand_result,
                    product_type_result, class_maps):

        candidates = [
            self._build_sku_candidate(rank + 1, top2_indices[rank], top2_probs[rank], class_maps)
            for rank in range(len(top2_indices))
        ]

        return {            
                'image_features': {
                    'color_cls':        color_result,
                    'brand_cls':        brand_result,
                    'product_type_cls': product_type_result,
                },
                'sku_candidates': candidates,            
        }
    
    def classification_only_sku(self, img: Image.Image):
        preprocessed_img = self.__preprocess(img)
        
        image_batch = preprocessed_img.unsqueeze(0)
        self.__model.eval()
        
                
        with torch.no_grad():
            out = self.__model(image_batch)            
            probs = torch.nn.functional.softmax(out, dim=1)            
            top2_probs, top2_indices = torch.topk(probs, k=2, dim=1)
        
        top2_indices = top2_indices[0].tolist()      
        top2_probs = top2_probs[0].tolist()
        
           
        label = int(class_maps[top2_indices[0]])

        result = {
                'super_class': label,
                'agregated_features': self.df[self.df['SINTETIC_ID_FINAL'] == label].SINTETIC_LABEL.values[0],
                'skus':  ast.literal_eval(self.df[self.df['SINTETIC_ID_FINAL'] == label]['SKU'].tolist()[0]),
                'confidence':top2_probs[0],
                'color_cls': {'color':self.df[self.df['SINTETIC_ID_FINAL'] == label]['COR'].values[0]},
                'brand_cls': {'brand':self.df[self.df['SINTETIC_ID_FINAL'] == label]['MARCA'].values[0]},
                'product_type_cls': {'product_type':self.df[self.df['SINTETIC_ID_FINAL'] == label]['TIPO_PRODUTO'].values[0]},    
            }
        print(result)
        return result

    def classification(self, img: Image.Image, top_k=1):
        preprocessed_img = self.__preprocess(img)
        
        image_batch = preprocessed_img.unsqueeze(0)
        self.__model.eval()
        
                
        with torch.no_grad():
            out = self.__model(image_batch)            
            probs = torch.nn.functional.softmax(out, dim=1)            
            top2_probs, top2_indices = torch.topk(probs, k=2, dim=1)
        
        top2_indices = top2_indices[0].tolist()      
        top2_probs = top2_probs[0].tolist()
        
        color_result = colorClsService.classification(img)
        brand_result = brandClsService.classification(img)
        product_type_result = productTypeCLSService.classification(img)
            
        

        if top_k == 1:
            result = self._generate_return_top1(top2_probs, 
                                          top2_indices,
                                          color_result, 
                                          brand_result, 
                                          product_type_result,
                                          class_maps)
            return result
        result = self._generate_return(top2_probs,
                                          top2_indices,
                                          color_result,
                                          brand_result,
                                          product_type_result,
                                          class_maps)

        return result
        