import joblib 
from v1.utils.image_utils import data_transforms_yolo
from PIL import Image
from dotenv import load_dotenv
from pathlib import Path 
import torch
from fastapi import HTTPException 

load_dotenv()

class_map = [
    "MWO - FIT - PLACA POTENCIA",
    "LAV - FIT - ELETROBOMBA DE DRENAGEM",
    "LAV - FIT - PLACA POTENCIA-CONTROLE ELETRONICO",
    "LAV - FIT - PLACA INTERFACE",
    "LAV - FIT - VALVULA",
    "LAV - FIT - CJ.MECANISMO",
    "LAV - FIT - ATUADOR DE FREIO",
    "REFRI - FIT - PLACA POTENCIA",
    "REFRI - FIT - COMPRESSOR",
    "MWO - FIT - MAGNETRON",
    "LAV - FIT - MOTOR",
    "LAV - FIT - MANGUEIRA",
    "LAV - FIT - CORREIA",
    "MWO - FIT - CAPACITOR"
]

class Components_Detection():
    
    def __init__(self):        
        
        # 1. Carregamento do modelo (ajustado para robustez no Docker)
        # Assumindo que o arquivo de serviço (/app/v1/services) está três níveis abaixo da raiz (/app).
        base_dir = Path(__file__).parent.parent.parent.parent
        model_path = base_dir / "data" / "components_detection_model" / "model" / "data" / "model.pth"
        
        try:
            # Carrega o modelo PyTorch
            self.model = torch.load(model_path, map_location=torch.device('cpu'))
            print(f"Modelo PyTorch de classificação carregado de: {model_path}")
        except FileNotFoundError:
            # Lança o erro se o caminho estiver incorreto
            raise FileNotFoundError(f"O arquivo do modelo não foi encontrado em: {model_path}")
        except Exception as e:
            # Trata outros erros de carregamento de PyTorch
            raise Exception(f"Erro ao carregar o modelo PyTorch: {e}")
            
        # Garante que o modelo esteja em modo de avaliação.
        self.model.eval()
        
        
    def __preprocess(self, img: Image.Image):
        # Utiliza a função de pré-processamento existente
        return data_transforms_yolo(img)

    
    def classification(self, img: Image.Image):
        preprocessed_img = self.__preprocess(img)
        # Adiciona dimensão de batch e move para o dispositivo (CPU)
        image_batch = preprocessed_img.unsqueeze(0).to(torch.device('cpu')) 
        
        with torch.no_grad():
            # 2. Executa a inferência
            logits = self.model(image_batch)
            
        # 3. Pós-processamento: Extrai a classe com maior probabilidade
        try:

            class_id_tensor = torch.argmax(logits, dim=1)
            class_id_tensor = class_id_tensor.item() # Converte o tensor para um inteiro Python
            response_data = {"class_id": class_id_tensor} 
            predicted_index = response_data['class_id']
            predicted_class_name = class_map[predicted_index]

            return {
                "class_id": predicted_class_name
               
            }
        
        except Exception as e:
            # Em caso de falha no pós-processamento, registra o erro e retorna None
            print(f"Erro no pós-processamento da classificação: {e}")
            return None