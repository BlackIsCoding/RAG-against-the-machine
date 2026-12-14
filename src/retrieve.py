"""BM25 retrieval of chunks from the saved index."""

import json
import Stemmer
import bm25s
import pathlib

from typing import Any, Dict, List, Tuple, Optional


class Retrieve:
    """Retrieve relevant chunks using BM25 lexical search."""

    def __init__(self) -> None:
        """Load the saved index and chunks."""
        index: Optional[
            Tuple[Dict[str, Any], List[Dict[str, Any]]]
        ] = self.load_index()
        if index is None:
            raise ValueError("index files are not found try to re-index")
        self.index: Tuple[Dict[str, Any], List[Dict[str, Any]]] = index

    @staticmethod
    def load_index() -> Optional[
        Tuple[Dict[str, Any], List[Dict[str, Any]]]
    ]:
        """Load the index statistics and saved chunks.

        Returns:
            A tuple containing the index dictionary and saved chunks.
        """
        index_paths: list[str] = ["data/processed/index.json",
                                  "data/processed/chunks.json"]
        index_exist: bool = all(
            pathlib.Path(path).exists() for path in index_paths)
        if not index_exist:
            return None
        with open("data/processed/index.json", "r") as f:
            index_save: Any = json.load(f)
            if not isinstance(index_save, dict):
                raise TypeError()
        with open("data/processed/chunks.json", "r") as f:
            chunks_save: Any = json.load(f)
            if not isinstance(chunks_save, list):
                raise TypeError()
        return index_save, chunks_save

    @staticmethod
    def calculate_bm25(
        idf: float,
        tf: int,
        doc_len: int,
        avg_len: float
    ) -> float:
        """Calculate the BM25 score for a term in a document.

        Args:
            idf: Inverse document frequency of the term.
            tf: Term frequency in the document.
            doc_len: Length of the document.
            avg_len: Average document length in the corpus.

        Returns:
            The BM25 score.
        """
        k1: float
        b: float
        k1, b = 1.5, 0.75
        numerator: float = tf * (k1 + 1)
        denominator: float = tf + k1 * (1 - b + b * (doc_len / avg_len))
        return idf * (numerator / denominator)

    @staticmethod
    def return_topk(
        scores: Dict[int, float],
        top_k: int
    ) -> Dict[int, float]:
        """Return the top-k chunks ordered by descending score.

        Args:
            scores: Mapping of chunk IDs to their BM25 scores.
            top_k: Maximum number of results to return.

        Returns:
            A dictionary containing the top-k chunk IDs and scores.
        """
        topk_chunks: List[int] = sorted(
            scores, key=lambda chunk_id: scores[chunk_id], reverse=True
        )[:top_k]
        results: Dict[int, float] = {}
        for id in topk_chunks:
            results[id] = scores[id]
        return results

    def lexical_search(
        self,
        query: str,
        k: int
    ) -> Dict[int, float]:
        """Retrieve the most relevant chunks for a query using BM25.

        Args:
            query: The user's search query.
            k: Maximum number of chunks to retrieve.

        Returns:
            A dictionary mapping chunk IDs to BM25 scores.
        """
        en_stem: Any = Stemmer.Stemmer("english")
        tokenized_query: Any = bm25s.tokenize(query, stemmer=en_stem)
        query_words: List[str] = list(set(tokenized_query.vocab))
        index_save: Dict[str, Any]
        index_save, _ = self.index

        scores: Dict[int, float] = {}

        for word in query_words:
            if word not in index_save:
                continue

            word_info: Dict[str, Any] = index_save[word]

            for chunk in word_info['apperance']:
                chunk_id: int = chunk['chunk']
                chunk_tf: int = chunk['tf']

                score: float = self.calculate_bm25(
                    word_info['idf'],
                    chunk_tf,
                    index_save['document_lengths'][chunk_id],
                    index_save['average_lenght']
                )

                if chunk_id not in scores:
                    scores[chunk_id] = 0

                scores[chunk_id] += score
        return self.return_topk(scores, k)

    def return_chunks(
        self,
        query: str,
        k: int
    ) -> List[Dict[str, Any]]:
        """Return metadata for the top-k retrieved chunks.

        Args:
            query: The user's search query.
            k: Maximum number of chunks to retrieve.

        Returns:
            A list containing the file path and character positions
            of each retrieved chunk.
        """
        topk_chunks: List[int] = list(self.lexical_search(query, k))
        saved_chunks: List[Dict[str, Any]] = self.index[1]
        strings: List[Dict[str, Any]] = []

        for id in topk_chunks:
            chunk_path: str = saved_chunks[id]['chunk_infos']['file_path']
            first_char: int = (
                saved_chunks[id]['chunk_infos']['first_character_index']
            )
            last_char: int = (
                saved_chunks[id]['chunk_infos']['last_character_index']
            )
            strings.append({
                "file_path": chunk_path,
                "first_character_index": first_char,
                "last_character_index": last_char
            })

        return strings

    def return_chunks_text(
        self,
        query: str,
        k: int
    ) -> List[Dict[str, Any]]:
        """Return metadata and text for the top-k retrieved chunks.

        Args:
            query: The user's search query.
            k: Maximum number of chunks to retrieve.

        Returns:
            A list containing each retrieved chunk's metadata and text.
        """
        topk_chunks: List[int] = list(self.lexical_search(query, k))
        saved_chunks: List[Dict[str, Any]] = self.index[1]
        strings: List[Dict[str, Any]] = []

        for id in topk_chunks:
            chunk_path: str = saved_chunks[id]['chunk_infos']['file_path']
            first_char: int = (
                saved_chunks[id]['chunk_infos']['first_character_index']
            )
            last_char: int = (
                saved_chunks[id]['chunk_infos']['last_character_index']
            )
            text: str = saved_chunks[id]['text']
            strings.append({
                "file_path": chunk_path,
                "first_character_index": first_char,
                "last_character_index": last_char,
                "text": text
            })

        return strings
