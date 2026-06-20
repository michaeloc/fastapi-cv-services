import os
import re
import json
from openai import OpenAI 
from dotenv import load_dotenv


load_dotenv()

class ModelHandling(object):
    def __init__(self, device: str = "cpu") -> None:
        self.VL_MODEL = os.getenv("ALB_VL_MODEL")
        self.BASE_URL = os.getenv("ALB_BASE_URL")
        self.API_KEY = os.getenv("ALB_API_KEY")

        print(f"self.BASE_URL: {self.BASE_URL}")
        print(f"self.API_KEY: {self.API_KEY}")

        self.CLIENT = OpenAI(
            api_key=self.API_KEY,
            base_url=self.BASE_URL,
        )

    def runModel(self, quest: str, base64_image: str, tokens: int):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url", 
                        "image_url": f"data:image;base64,{base64_image}"
                    },
                    {
                        "type": "text",
                        "text": quest
                    },
                ],
            }
        ]

        response = self.CLIENT.chat.completions.create(
            model = self.VL_MODEL,
            messages=messages
        )

        match = re.search(r"```json(.*?)```", response.choices[0].message.content, re.DOTALL)
        if match:
            try:
                json_part = match.group(1)
                response = json.loads(json_part)
                print(response)
                return response
            except Exception as ex:
                print(f"Error: {ex}")
                print(f"Model response is: {response}")
                return {}
        else:
            return {}
    
    def runAlgorithm(self, img: str = None, orig_pdf: str = None):
        results = []
        merged_json = {}
        quest_list = [
            """
            You are an expert in extracting data from documents and invoices. Your task is to return the following data from the image (invoice) as a json containing all the requested pairs of data and key provided as following:
            1- qual o Numero da Nota, Data de Emissao, Perfeitura Municipal, Código de serviço (Código do serviço)? The json keys related to these values must be 'number', 'date', 'municipal' and 'servicecode', respectively.
            2- what is the service provider (or prestador de servicos) in this invoice? Provide the name, cnpj, address, cep, email address and contact info. The json keys related to these values must be 'name', 'cnpj', 'address', 'cep', 'email' and 'contact', respectively. If you can not find any, return '' value.
            3- what is the service receiver (or tomador) in this invoice? Provide the name, cnpj and address. The json keys related to these values must be 'tomadorname', 'tomadorcnpj' and 'tomadoraddress'.
            4- Qual é valor liquido, Alíquota, ISS, PIS, COFINS, INSS, CSLL, IRRF. The json keys related to these values must be 'valor', 'aliq', 'iss', 'pis', 'cofins', 'inss', 'csll' and 'irrf'. If you can not find any, return '0.0' value.
            5- Create a final json output by collecting all the extracted data in previous tasks.
            """
        ]
        quest_tokens = [1024]

        for i, quest in enumerate(quest_list[:1]):
            response = self.runModel(quest, img, quest_tokens[i])
            results.append(response)
    
        merged_json = {key: value for json_obj in results for key, value in json_obj.items()}
            
        return merged_json