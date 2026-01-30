from transformers import AutoTokenizer, AutoModel
import torch

class MultilingualE5Embeddings:
    def __init__(self, model_name="intfloat/multilingual-e5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

    def generate_embeddings(self, text_chunks):
        embeddings = []
        for chunk in text_chunks:
            inputs = self.tokenizer(chunk, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                outputs = self.model(**inputs)
                chunk_embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
                embeddings.append(chunk_embedding)
        return embeddings
# Example usage:  
# multilingual_e5 = MultilingualE5Embeddings()