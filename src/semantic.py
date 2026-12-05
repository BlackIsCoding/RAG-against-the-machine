import sentence_transformers
import pathlib
import json
import numpy
import hashlib

class Semantic():
    def __init__(self, chunks_text, max_size):
        self.chunks = chunks_text
        self.model = sentence_transformers.SentenceTransformer("all-MiniLM-L6-v2")
        self.max_size = max_size
        self.model_name = "all-MiniLM-L6-v2"

    def encode_chunks(self):
        return self.model.encode(self.chunks, normalize_embeddings=True)

    def get_corpus_hash(self):
        corpus = json.dumps({
            "texts": self.chunks,
            "max_size": self.max_size,
            "model": self.model_name
        })
        return hashlib.sha256(corpus.encode()).hexdigest()

    def corpus_changed(self):
        hash_path = pathlib.Path("data/processed/vector_hash.json")
        vector_path = pathlib.Path("data/processed/vector_index.json")
        if not hash_path.exists() or not vector_path.exists():
            return True
        try:
            with open(hash_path, "r") as f:
                saved_hash = json.load(f)["hash"]
            with open(vector_path, "r") as f:
                json.load(f)
        except (json.JSONDecodeError, KeyError):
            return True
        return saved_hash != self.get_corpus_hash()

    def save_index(self):
        if self.corpus_changed():
            vector_chunks = {}

            encoded_chunks = self.encode_chunks()
            for index, vector in enumerate(encoded_chunks):
                vector_chunks[index] = vector.tolist()

            save_path = pathlib.Path("data/processed/vector_index.json")
            save_path.parent.mkdir(parents=True, exist_ok=True)

            with open(save_path, "w") as f:
                json.dump(vector_chunks, f)

            with open("data/processed/vector_hash.json", "w") as f:
                json.dump({"hash": self.get_corpus_hash()}, f)
    
    def load_index(self):
        with open("data/processed/vector_index.json", "r") as f:
            return numpy.array(list(json.load(f).values()))


    def semantic_search(self, query, top_k):
        self.save_index()
        chunks = self.load_index()

        query = self.model.encode(query, normalize_embeddings=True)
        similarity = chunks @ query
        top_results = similarity.argsort()[::-1][:top_k]

        mapped_chunks = {}
        for id in top_results:
            mapped_chunks[id] = similarity[id]

        return mapped_chunks