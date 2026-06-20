from PIL import Image
from transformers import AutoProcessor, AutoModel

SIGLIP_BASE_MODEL = "google/siglip-base-patch16-224"


class ProductEmbeddings(object):

    def __init__(self):
        self.model = AutoModel.from_pretrained(SIGLIP_BASE_MODEL)
        self.processor = AutoProcessor.from_pretrained(SIGLIP_BASE_MODEL)

    def preprocess(self, img: Image.Image):
        inputs = self.processor(
            images=[img], 
            padding="max_length", 
            truncation=True, 
            return_tensors="pt"
            )

        return inputs

    def get_embeddings(self, img: Image.Image):
        inputs = self.preprocess(img)
        image_features = self.model.get_image_features(**inputs)
        vector = image_features.detach().cpu().numpy()
        return vector