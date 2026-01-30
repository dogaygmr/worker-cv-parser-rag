from transformers import LayoutLMTokenizer, LayoutLMModel
import torch

class LayoutLMEmbeddings:
    def __init__(self):
        self.tokenizer = LayoutLMTokenizer.from_pretrained('microsoft/layoutlm-base-uncased')
        self.model = LayoutLMModel.from_pretrained('microsoft/layoutlm-base-uncased')

    def generate_embeddings(self, text_chunks):
        embeddings = []
        for chunk in text_chunks:
            inputs = self.tokenizer(chunk, return_tensors='pt', padding=True, truncation=True)
            with torch.no_grad():
                outputs = self.model(**inputs)
            # Get the embeddings from the last hidden state
            chunk_embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            embeddings.append(chunk_embedding)
        return embeddings
