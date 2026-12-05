from .retrieve import Retrieve
from .semantic import Semantic
import numpy as np

class Hybrid():
    def __init__(self, chunks_texts):
        self.chunks = chunks_texts

    def lexical(self, query, k):
        retr = Retrieve()
        return retr.lexical_search(query, k)

    def semantic(self, query, k):
        sem = Semantic(self.chunks)
        return sem.semantic_search(query, k)

    def rescale_vectors(self, scores):
        scores = np.array(scores)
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
        return 0.5 * semantic_search.get(chunk, 0 ) + 0.5 * lexical_search.get(chunk, 0)

    def hybrid_ranking(self, query, k):
        semantic_search = self.semantic(query, k)
        lexical_search = self.lexical(query, k)
        common_chunks = list(set(semantic_search) | set(lexical_search))

        scaled_lexical = self.rescale_vectors(list(lexical_search.values()))
        scaled_semantic = self.rescale_vectors(list(semantic_search.values()))

        semantic_search = self.reconstruct(semantic_search, scaled_semantic)
        lexical_search = self.reconstruct(lexical_search, scaled_lexical)

        hybrid_mapping = {}
        for chunk in common_chunks:
            hybrid_mapping[chunk] = self.hybrid_score(semantic_search, lexical_search, chunk)

        return sorted(hybrid_mapping,key=hybrid_mapping.get, reverse=True)[:k]
