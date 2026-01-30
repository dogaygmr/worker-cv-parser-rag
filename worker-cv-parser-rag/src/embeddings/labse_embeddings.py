from transformers import AutoTokenizer, AutoModel
import torch

class LaBSEEmbeddings:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("setu4993/LaBSE")
        self.model = AutoModel.from_pretrained("setu4993/LaBSE")

    def generate_embeddings(self, text_chunks):
        embeddings = []
        for chunk in text_chunks:
            inputs = self.tokenizer(chunk, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use the mean pooling of the last hidden state as the embedding
                embeddings.append(outputs.last_hidden_state.mean(dim=1).squeeze().numpy())
        return embeddings
