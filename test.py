
import math
from collections import Counter

import Stemmer
import bm25s


class Retrieve:
    def __init__(self, strings):
        self.strings = strings
        self.stemmer = Stemmer.Stemmer("english")
        self.index = self.load_index(strings)

    def load_index(self, strings):
        tokenized = bm25s.tokenize(strings, stemmer=self.stemmer)

        # Convert token IDs back to words
        id_to_word = {
            token_id: word
            for word, token_id in tokenized.vocab.items()
        }

        documents = []

        for doc_ids in tokenized.ids:
            words = [id_to_word[token_id] for token_id in doc_ids]
            documents.append(Counter(words))

        total_documents = len(documents)
        document_lengths = [sum(doc.values()) for doc in documents]

        average_length = (
            sum(document_lengths) / total_documents
            if total_documents else 0
        )

        index = {}

        for doc_id, document in enumerate(documents):
            for word, tf in document.items():
                if word not in index:
                    index[word] = {
                        "df": 0,
                        "appearances": []
                    }

                index[word]["df"] += 1
                index[word]["appearances"].append({
                    "chunk": doc_id,
                    "tf": tf
                })

        for word in index:
            df = index[word]["df"]
            index[word]["idf"] = math.log(
                1 + (total_documents - df + 0.5) / (df + 0.5)
            )

        return index, document_lengths, average_length

    @staticmethod
    def calculate_bm25(idf, tf, doc_len, avg_len):
        k1, b = 1.5, 0.75

        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * (doc_len / avg_len))

        return idf * (numerator / denominator)

    @staticmethod
    def return_topk(scores, top_k):
        return dict(
            sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        )

    def lexical_search(self, query: str, k: int):
        tokenized_query = bm25s.tokenize(query, stemmer=self.stemmer)
        query_words = list(tokenized_query.vocab)

        index, document_lengths, average_length = self.index
        scores = {}

        for word in query_words:
            if word not in index:
                continue

            word_info = index[word]

            for chunk in word_info["appearances"]:
                chunk_id = chunk["chunk"]

                score = self.calculate_bm25(
                    word_info["idf"],
                    chunk["tf"],
                    document_lengths[chunk_id],
                    average_length
                )

                scores[chunk_id] = scores.get(chunk_id, 0) + score

        return self.return_topk(scores, k)

    def return_chunks_text(self, query: str, k: int):
        top_chunks = self.lexical_search(query, k)

        return [
            {
                "chunk_id": chunk_id,
                "text": self.strings[chunk_id]
            }
            for chunk_id in top_chunks
        ]


import sentence_transformers
import numpy


class Semantic:
    def __init__(self, chunks_text):
        self.chunks = chunks_text
        self.model = sentence_transformers.SentenceTransformer(
            "all-MiniLM-L6-v2"
        )
        self.vectors = self.encode_chunks()

    def encode_chunks(self):
        return self.model.encode(
            self.chunks,
            normalize_embeddings=True
        )

    def vector_index(self):
        vector_chunks = {}

        for index, vector in enumerate(self.vectors):
            vector_chunks[index] = vector

        return vector_chunks

    def semantic_search(self, query, top_k):
        query_vector = self.model.encode(
            query,
            normalize_embeddings=True
        )

        similarity = self.vectors @ query_vector
        top_results = similarity.argsort()[::-1][:top_k]

        mapped_chunks = {}
        for id in top_results:
            mapped_chunks[int(id)] = float(similarity[id])

        return mapped_chunks

    def return_chunks_text(self, query, top_k):
        top_chunks = self.semantic_search(query, top_k)

        return [
            {
                "chunk_id": chunk_id,
                "text": self.chunks[chunk_id]
            }
            for chunk_id in top_chunks
        ]




import numpy as np


class Hybrid:
    def __init__(self, chunks_texts):
        self.chunks = chunks_texts
        self.retr = Retrieve(chunks_texts)
        self.sem = Semantic(chunks_texts)

    def lexical(self, query, k):
        return self.retr.lexical_search(query, k)

    def semantic(self, query, k):
        return self.sem.semantic_search(query, k)

    def rescale_vectors(self, scores):
        scores = np.array(scores)

        if len(scores) == 0:
            return scores

        maxi = max(scores)
        mini = min(scores)

        if maxi == mini:
            return np.zeros_like(scores)

        return (scores - mini) / (maxi - mini)

    def reconstruct(self, dictionary, vector):
        for i, k in enumerate(dictionary):
            dictionary[k] = vector[i]
        return dictionary

    def hybrid_score(self, semantic_search, lexical_search, chunk):
        return (
            0.5 * semantic_search.get(chunk, 0)
            + 0.5 * lexical_search.get(chunk, 0)
        )

    def hybrid_ranking(self, query, k):
        semantic_search = self.semantic(query, k)
        lexical_search = self.lexical(query, k)
        print("Semantic:", semantic_search)
        print("Lexical:", lexical_search)

        common_chunks = list(
            set(semantic_search) | set(lexical_search)
        )

        scaled_lexical = self.rescale_vectors(
            list(lexical_search.values())
        )
        scaled_semantic = self.rescale_vectors(
            list(semantic_search.values())
        )

        semantic_search = self.reconstruct(
            semantic_search, scaled_semantic
        )
        lexical_search = self.reconstruct(
            lexical_search, scaled_lexical
        )
        print("Semantic:", semantic_search)
        print("Lexical:", lexical_search)

        hybrid_mapping = {}

        for chunk in common_chunks:
            hybrid_mapping[chunk] = self.hybrid_score(
                semantic_search,
                lexical_search,
                chunk
            )

        return sorted(
            hybrid_mapping,
            key=hybrid_mapping.get,
            reverse=True
        )[:k]

    def return_chunks_text(self, query, k):
        top_chunks = self.hybrid_ranking(query, k)

        return [
            {
                "chunk_id": chunk_id,
                "text": self.chunks[chunk_id]
            }
            for chunk_id in top_chunks
        ]


texts = ["berserk kentaru miura", "cristiano ronaldo player"]

rer = Retrieve(texts)
print(rer.lexical_search("football", 3))
print(rer.return_chunks_text("football", 3))

sem = Semantic(texts)
print(sem.semantic_search("football", 3))

hy = Hybrid(texts)
print(hy.hybrid_ranking("football", 3))
