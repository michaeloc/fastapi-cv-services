import json

import timm
import os 
import mlflow
from dotenv import load_dotenv
from torchvision import transforms
from PIL import Image
import torch

load_dotenv()
QUALITY_PERCENTILES_PATH = '../data/percentiles_by_product_type.json'

def load_quality_params_by_product():
    with open(QUALITY_PERCENTILES_PATH, 'r') as f:
        return json.load(f)

QUALITY_GERAL_PARAMS = {
    'QTD_Amassados': {'33.3%': 1.0, '66.6%': 10.0},
    'QTD_Riscos': {'33.3%': 3.0, '66.6%': 23.2},
    'area_defect_ratio': {'33.3%': 0.0025, '66.6%': 0.0449}
}

def get_quality_decider():
    return QualityDecider(QUALITY_GERAL_PARAMS)

def get_quality_decider_by_product_type():
    percentiles_by_product_type = load_quality_params_by_product()
    return QualityDeciderProductType(percentiles_by_product_type)

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]
)

class QualityDecider:
    def __init__(self, percentiles):
        self.percentiles = percentiles

    def __call__(self, row):
        qtd_amassados = row['QTD_Amassados']
        qtd_riscos = row['QTD_Riscos']
        area_defect_ratio = row['bbox_ratio_related2seg_sum']

        amassados_th = self.percentiles['QTD_Amassados']['33.3%']
        quality = 'BOM'
        
        # Decision based on the quantitity of amassados and area defect ratio
        if qtd_amassados > amassados_th:
            # Tendo amassado ele só pode ser bom ou muito bom
            if area_defect_ratio > self.percentiles['area_defect_ratio']['66.6%']:
                quality = 'BOM'
            else:
                quality = 'MUITO BOM'
        else:
            # Sem amassado, pode ser excelente, muito bom ou bom. Sendo assim é decidido pelo area_defect_ratio
            if area_defect_ratio < self.percentiles['area_defect_ratio']['33.3%']:
                quality = 'EXCELENTE'
            elif area_defect_ratio < self.percentiles['area_defect_ratio']['66.6%']:
                quality = 'MUITO BOM'
            else:
                quality = 'BOM'
        
        return quality
    
class QualityDeciderProductType:
    def __init__(self, percentiles):
        self.percentiles = percentiles

    def __call__(self, row):
        qtd_amassados = row['QTD_Amassados']
        qtd_riscos = row['QTD_Riscos']
        area_defect_ratio = row['bbox_ratio_related2seg_sum']
        product_type = row.get('product_type', 'NOT_DEFINED')
        
        print('\n\n')
        print(self.percentiles.keys())
        print(product_type)
        print('\n\n')

        if product_type in self.percentiles.keys():
             percentiles_decider = self.percentiles[product_type]
        else:
            return 'NOT_DEFINED'

        quality = 'BOM'
        amassados_th = percentiles_decider['QTD_Amassados']['33.3%']
        # Decision based on the quantitity of amassados and area defect ratio
        if qtd_amassados > amassados_th:
            # Tendo amassado ele só pode ser bom ou muito bom
            if area_defect_ratio > percentiles_decider['area_defect_ratio']['66.3%']:
                quality = 'BOM'
            else:
                quality = 'MUITO BOM'
        else:
            # Sem amassado, pode ser excelente, muito bom ou bom. Sendo assim é decidido pelo area_defect_ratio
            if area_defect_ratio < percentiles_decider['area_defect_ratio']['33.3%']:
                quality = 'EXCELENTE'
            elif area_defect_ratio < percentiles_decider['area_defect_ratio']['66.6%']:
                quality = 'MUITO BOM'
            else:
                quality = 'BOM'
        
        return quality
    

class DefectClassifier(object):
    # General mlflow server connection information
    USER = os.getenv("MLFLOW_USER")
    PASSWORD = os.getenv('MLFLOW_PASSWORD')
    REMOTE_MLFLOW_SERVER = os.getenv('REMOTE_MLFLOW_SERVER')
    PORT = int(os.getenv('MLFLOW_PORT'))
    EXPERIMENT_NAME = "bbox_defect_classification"

    def __init__(self):
        self.model_name = "resnet18"
        self.num_classes = 7
        self.model = timm.create_model(
            self.model_name, 
            pretrained=True, 
            num_classes=self.num_classes
        )
        self.weight_path = "/data/bbox_defect_classification_model/checkpoints/model.pt"
        if os.path.exists(self.weight_path):
            weights = torch.load(self.weight_path)
            self.model.load_state_dict(weights)
        else:
            print(self.weight_path, "does not exist.")
            os.exit()
        # print("Model loaded")
        # print(self.model)
        self.label2id = {
            "Quebrado": 0,
            "Amarelado": 1,
            "Amassado": 2,
            "Manchado": 3,
            "Oxidado": 4,
            "Risco": 5,
            "SemDefeito": 6
        }
        self.device = 'cpu'
        self.id2label = {value:key for key, value in self.label2id.items()}

    def get_label_id(self, label:str):
        return self.label2id.get(label, 6)

    def mapping_output(self, probabilities: list):
        outputs = []
        for pred in probabilities:
            output = {}
            for pos, value in enumerate(pred):
                output[self.id2label.get(pos, "NotFound")] = round(value, 4)
            outputs.append(output)
        return outputs
    
    def from_onehot_to_labels(self, one_hot_outputs: list):
        list_of_defects = []
        for idx, count in enumerate(one_hot_outputs):
            if count>=1:
                list_of_defects.append(self.id2label[idx])
        return list(set(list_of_defects))
    
    def mapping_output_count(self, probabilities: list):
        one_hot_outputs = [0] * len(self.id2label)
        threshold = 0.3
        for pred in probabilities:
            for pos, value in enumerate(pred):
                if value >= threshold:
                    one_hot_outputs[pos] += 1
        return one_hot_outputs

    def classify(self, img: Image.Image, mapping_type):
        img = transform(img)
        img = img.unsqueeze(0)

        with torch.no_grad():
            output = self.model(img.to(self.device))
            probabilities = torch.nn.functional.softmax(output, dim=1)
            probabilities = probabilities.detach().cpu().numpy().tolist()
            if mapping_type == 'count':
                return self.mapping_output_count(probabilities)
            else:
                return self.mapping_output(probabilities)


if __name__ == "__main__":
    dc = DefectClassifier()
        