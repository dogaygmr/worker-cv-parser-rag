from transformers import T5Tokenizer, T5Model
import torch

class T5Embeddings:
    def __init__(self):
        self.tokenizer = T5Tokenizer.from_pretrained('t5-small')
        self.model = T5Model.from_pretrained('t5-small')

    def generate_embeddings(self, text_chunks):
        embeddings = []
        for chunk in text_chunks:
            inputs = self.tokenizer(chunk, return_tensors='pt', padding=True, truncation=True)
            with torch.no_grad():
                # Specify decoder_input_ids to avoid the error
                decoder_input_ids = torch.zeros((inputs['input_ids'].shape[0], 1), dtype=torch.long)
                outputs = self.model(input_ids=inputs['input_ids'], decoder_input_ids=decoder_input_ids)
            # Get the embeddings from the encoder last hidden state
            chunk_embedding = outputs.encoder_last_hidden_state.mean(dim=1).squeeze().numpy()
            embeddings.append(chunk_embedding)
        return embeddings
