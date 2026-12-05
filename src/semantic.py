import sentence_transformers
import pathlib
import json
import numpy

class Semantic():
    def __init__(self, chunks_text):
        self.chunks = chunks_text
        self.model = sentence_transformers.SentenceTransformer("all-MiniLM-L6-v2")

    def encode_chunks(self):
        return self.model.encode(self.chunks, normalize_embeddings=True)

    def vector_index(self):
        vector_chunks = {}
        
        encoded_chunks = self.encode_chunks()
        for index, vector in enumerate(encoded_chunks):
            vector_chunks[index] = vector.tolist()

        save_path = "data/processed/vector_index.json"
        save = pathlib.Path(save_path)
        save.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(vector_chunks, f)


    def semantic_search(self, query, top_k):
        model = self.model
        with open("data/processed/vector_index.json") as f:
            chunks = numpy.array(list(json.load(f).values()))
        
        query = model.encode(query, normalize_embeddings=True)
        similarity = chunks @ query
        top_results = similarity.argsort()[::-1][:top_k]

        mapped_chunks = {}
        for id in top_results:
            mapped_chunks[id] = similarity[id]

        return mapped_chunks