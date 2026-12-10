
from typing import Dict, List

import numpy as np

from .retrieve import Retrieve
from .semantic import Semantic


class Hybrid:
    """Combine lexical and semantic retrieval scores."""

    def __init__(self, chunks_texts: List[str]) -> None:
        """Initialize the hybrid retriever.

        Args:
            chunks_texts: Text content of all indexed chunks.
        """
        self.chunks = chunks_texts

    def lexical(self, query: str, k: int) -> Dict[int, float]:
        """Retrieve the top-k chunks using lexical search.

        Args:
            query: The user's search query.
            k: Maximum number of results to retrieve.

        Returns:
            A dictionary mapping chunk IDs to lexical scores.
        """
        retr = Retrieve()
        return retr.lexical_search(query, k)

    def semantic(self, query: str, k: int) -> Dict[int, float]:
        """Retrieve the top-k chunks using semantic search.

        Args:
            query: The user's search query.
            k: Maximum number of results to retrieve.

        Returns:
            A dictionary mapping chunk IDs to semantic scores.
        """
        sem = Semantic(self.chunks, 2000)
        return sem.semantic_search(query, k)

    def rescale_vectors(self, scores: List[float]) -> np.ndarray:
        """Rescale scores to the range between zero and one.

        Args:
            scores: List of retrieval scores.

        Returns:
            A NumPy array containing the rescaled scores.
        """
        scores_array: np.ndarray = np.array(scores)
        maxi = max(scores_array)
        mini = min(scores_array)
        if maxi == mini:
            return np.zeros_like(scores_array)
        return (scores_array - mini) / (maxi - mini)

    def reconstruct(
        self,
        dictionary: Dict[int, float],
        vector: np.ndarray
    ) -> Dict[int, float]:
        """Replace dictionary values with corresponding vector values.

        Args:
            dictionary: Mapping of chunk IDs to their original scores.
            vector: Array containing the replacement scores.

        Returns:
            The updated dictionary.
        """
        for i, k in enumerate(dictionary):
            dictionary[k] = vector[i]
        return dictionary

    def hybrid_score(
        self,
        semantic_search: Dict[int, float],
        lexical_search: Dict[int, float],
        chunk: int
    ) -> float:
        """Calculate the combined score for a chunk.

        Args:
            semantic_search: Mapping of chunk IDs to semantic scores.
            lexical_search: Mapping of chunk IDs to lexical scores.
            chunk: ID of the chunk to score.

        Returns:
            The average of the semantic and lexical scores.
        """
        return (
            0.5 * semantic_search.get(chunk, 0)
            + 0.5 * lexical_search.get(chunk, 0)
        )

    def hybrid_ranking(self, query: str, k: int) -> List[int]:
        """Rank chunks using combined semantic and lexical scores.

        Args:
            query: The user's search query.
            k: Maximum number of chunk IDs to return.

        Returns:
            Chunk IDs ordered by descending hybrid score.
        """
        semantic_search = self.semantic(query, k)
        lexical_search = self.lexical(query, k)
        common_chunks = list(set(semantic_search) | set(lexical_search))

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

        hybrid_mapping = {}
        for chunk in common_chunks:
            hybrid_mapping[chunk] = self.hybrid_score(
                semantic_search, lexical_search, chunk
            )

        return sorted(
            hybrid_mapping,
            key=lambda chunk: hybrid_mapping[chunk],
            reverse=True
        )[:k]
