import openai
import numpy as np

class OpenAIEmbeddings:
    def __init__(self, api_key):
        openai.api_key = api_key

    def generate_embeddings(self, text_chunks):
        embeddings = []
        for chunk in text_chunks:
            response = openai.Embedding.create(
                input=chunk,
                model="text-embedding-ada-002"
            )
            chunk_embedding = np.array(response['data'][0]['embedding'])
            embeddings.append(chunk_embedding)
        return embeddings
