from transformers import BertTokenizer, BertModel
import torch

class BertEmbeddings:
    def __init__(self):
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertModel.from_pretrained('bert-base-uncased')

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