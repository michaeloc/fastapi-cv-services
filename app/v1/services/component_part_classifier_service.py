import os
import torch
import pandas as pd
import numpy as np
from PIL import Image
from v1.utils.image_utils import data_transforms
from dotenv import load_dotenv
import cloudpickle
from pathlib import Path 

# Suporte para carregar modelos serializados com bibliotecas de terceiros
torch.serialization.add_safe_globals([cloudpickle])
load_dotenv()

class ComponentPartClassifier(object):
    def __init__(self):        
        # 1. Definição de Caminhos (Padrão CI/CD: CSVs na raiz de /data)
        data_root = Path("/data")
        model_path = data_root / "component_part_classification_model" / "model" / "data" / "model.pth"
        
        self.map_path = data_root / "mapeamento_classes.csv"
        self.info_path = data_root / "pecas_e_produtos.csv"
        
        self.full_mapping = {}
        self.__model = None

        # 2. Verificação e Download do Modelo (Auto-Recuperação)
        if not model_path.exists():
            print(f"⚠️ Modelo não encontrado em {model_path}. Iniciando download...")
            try:
                from download_models import DownloadModels, USER, PASSWORD, REMOTE_MLFLOW_SERVER, PORT
                dm = DownloadModels(USER, PASSWORD, REMOTE_MLFLOW_SERVER, PORT)
                dm.component_part_classification_model()
            except Exception as e:
                print(f"❌ Erro ao baixar modelo via MLflow: {e}")

        # 3. Carga do Modelo PyTorch
        try:
            self.__model = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
            self.__model.eval()
            print(f"✅ Modelo Component Part carregado: {model_path}")
        except Exception as e:
            print(f"❌ Erro ao carregar o modelo: {e}")

        # 4. Inicialização dos Metadados enriquecidos
        self._load_metadata()

    @property
    def model(self):
        return self.__model

    def __preprocess(self, img: Image.Image):
        """Transformações de imagem padrão do projeto"""
        return data_transforms(img)

    def _load_metadata(self):
        """
        Lê e consolida os CSVs, garantindo que o melhor registro de cada peça 
        (com SKU do produto) seja priorizado.
        """
        try:
            if self.map_path.exists() and self.info_path.exists():
                df_map = pd.read_csv(self.map_path)
                df_info = pd.read_csv(self.info_path, quotechar='"', skipinitialspace=True)
                
                # A. Normalização de colunas
                df_info.columns = [c.strip().lower() for c in df_info.columns]
                
                # B. Tratamento de Conflito de nomes de colunas (sku_produto duplicado)
                # Verifica se existem múltiplas colunas que se tornaram 'sku_produto'
                cols_count = df_info.columns.tolist().count('sku_produto')
                if cols_count > 1:
                    temp_cols = pd.Series(df_info.columns)
                    count = 0
                    for i, col in enumerate(temp_cols):
                        if col == 'sku_produto':
                            temp_cols[i] = f'sku_tmp_{count}'
                            count += 1
                    df_info.columns = temp_cols
                    # Consolida as colunas 'sku_tmp_X' em uma única 'sku_produto' pegando o primeiro valor válido
                    df_info['sku_produto'] = df_info.filter(like='sku_tmp_').bfill(axis=1).iloc[:, 0]

                # C. Esmagamento de registros (Data Consolidation)
                # Criamos uma flag para linhas que possuem informação real de SKU do Produto
                df_info['has_sku'] = df_info['sku_produto'].notna() & (df_info['sku_produto'].astype(str).str.len() > 3)
                
                # Ordenamos: Peças com SKU_PRODUTO preenchido vêm primeiro
                df_info = df_info.sort_values(by=['peca', 'has_sku'], ascending=[True, False])
                
                # Remove duplicatas mantendo a primeira ocorrência (a mais completa)
                df_info = df_info.drop_duplicates(subset=['peca'], keep='first')
                
                # D. Limpeza final de NaNs para o dicionário
                df_info = df_info.fillna('N/A').replace(['nan', 'NaN', 'None', ''], 'N/A')
                
                # Cria o dicionário de consulta indexado pelo SKU da Peça
                info_dict = df_info.set_index('peca').to_dict('index')

                for _, row in df_map.iterrows():
                    lbl = int(row['label_num'])
                    sku_key = str(row['sku_peca']).strip()
                    
                    # Busca no dicionário (case-insensitive fallback)
                    det = info_dict.get(sku_key, info_dict.get(sku_key.upper(), {}))
                    
                    self.full_mapping[lbl] = {
                        "sku_peca": sku_key,
                        "descricao": str(det.get('descricao', 'DESCRIÇÃO NÃO ENCONTRADA')).upper(),
                        "sku_produto": str(det.get('sku_produto', 'N/A')),
                        "stat": str(det.get('stat', '1.0'))
                    }
                print(f"📊 Metadados consolidados com sucesso: {len(self.full_mapping)} classes ativas.")
            else:
                print(f"⚠️ Erro: Ficheiros CSV não encontrados em {self.map_path.parent}")
        except Exception as e:
            print(f"⚠️ Falha no processamento de metadados: {e}")

    def classification(self, img: Image.Image):
        """Pipeline principal de inferência técnica"""
        if self.__model is None:
            return {"status": "error", "message": "O modelo não está disponível."}

        # 1. Inferência
        preprocessed_img = self.__preprocess(img)
        image_batch = preprocessed_img.unsqueeze(0)
        
        with torch.no_grad():
            output = self.__model(image_batch)
            probs = torch.nn.functional.softmax(output, dim=1)
            confidence, result_idx = torch.max(probs, 1)
        
        idx = result_idx.item()
        conf_val = confidence.item()

        # 2. Tradução de Resultados
        # Busca no mapping que consolidamos no _load_metadata
        dados = self.full_mapping.get(idx, {
            "sku_peca": f"CLASS_{idx}",
            "descricao": "N/A",
            "sku_produto": "N/A"
        })

        # 3. Regra de Confiança
        if conf_val <= 0.8:
            return {
                "status": "low_confidence",
                "confidence": conf_val,
                "label_index": idx,
                "sku_peca": dados.get("sku_peca"),
                "descricao": dados.get("descricao")
            }

        # 4. Resposta de Sucesso
        return {
            "status": "success",
            "confidence": conf_val,
            "label_index": idx,
            "sku_peca": dados.get("sku_peca"),
            "descricao": dados.get("descricao"),
            "sku_produto": dados.get("sku_produto")
        }