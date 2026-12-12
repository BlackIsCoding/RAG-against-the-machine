
import Stemmer
import bm25s
import math
import pathlib
import json
from tqdm import tqdm

from typing import Any, Dict, List


class Indexer:
    """Build, save, and load a BM25 lexical index."""

    def __init__(
        self,
        chunks: List[str],
        chunks_infos: List[Dict[str, Any]],
        max_size: int
    ) -> None:
        """Initialize the indexer.

        Args:
            chunks: Text content of the chunks to index.
            chunks_infos: Metadata and text associated with each chunk.
            max_size: Maximum chunk size used by the chunker.
        """
        self.chunks: List[Any] = chunks
        self.saved_chunks = chunks_infos
        self.words_stats = self.tokenize_chunks()
        self.max_size = max_size

    def reconstruct_chunks(self, tokenized: Any) -> List[List[str]]:
        """Reconstruct tokenized chunks using their vocabulary IDs.

        Args:
            tokenized: Tokenization result containing IDs and vocabulary.

        Returns:
            A list of chunks containing their reconstructed tokens.
        """
        id_to_word = {v: k for k, v in tokenized.vocab.items()}

        chunks = []
        for chunk in tqdm(tokenized.ids, desc="constructing words"):
            words = [id_to_word[token_id] for token_id in chunk]
            chunks.append(words)

        return chunks

    def tokenize_chunks(self) -> Dict[str, Any]:
        """Tokenize chunks and initialize word statistics.

        Returns:
            A dictionary containing each word's document frequency
            and appearance information.
        """
        chunks = self.chunks
        en_stem = Stemmer.Stemmer("english")
        tokenized = bm25s.tokenize(chunks, stemmer=en_stem)
        self.chunks = self.reconstruct_chunks(tokenized)
        words = list(tokenized.vocab)

        words_stats: Dict[str, Any] = {}
        for word in words:
            words_stats[word] = {"df": 0, "apperance": []}
        return words_stats

    def count_tf_df(self) -> Dict[str, Any]:
        """Calculate term frequency and document frequency.

        Returns:
            Word statistics containing document frequencies and
            each word's frequency in individual chunks.
        """
        stats = self.words_stats

        for i, chunk in enumerate(tqdm(self.chunks,
                                       desc="calculating tf/df of each term")):
            word_counts: Dict[str, int] = {}

            for word in chunk:
                word_counts[word] = word_counts.get(word, 0) + 1

            for word, tf in word_counts.items():
                stats[word]["df"] += 1
                stats[word]["apperance"].append({
                    "chunk": i,
                    "tf": tf
                })
        return stats

    def count_idf(self) -> Dict[str, Any]:
        """Calculate the inverse document frequency for each word.

        Returns:
            Word statistics including their IDF values.
        """
        stats = self.count_tf_df()
        for word in tqdm(stats, desc="calculating idf score for each term"):
            df = stats[word]['df']
            stats[word]['idf'] = math.log(
                1 + (len(self.chunks) - df + 0.5) / (df + 0.5)
            )
        return stats

    def average_length(self) -> Dict[str, Any]:
        """Calculate average chunk length and document lengths.

        Returns:
            Word statistics with document lengths and corpus information.
        """
        stats = self.count_idf()
        lenght = 0
        for chunk in tqdm(self.chunks,
                          desc="calculating total chunks lenght"):
            lenght += len(chunk)
        avgdl = lenght / len(self.chunks) if len(self.chunks) else 0

        document_lengths: List[int] = []
        for chunk in self.chunks:
            document_lengths.append(len(chunk))

        stats["document_lengths"] = document_lengths
        stats['average_lenght'] = avgdl
        stats['total_documents'] = len(self.chunks)
        self.words_stats = stats
        return stats

    def save_index(self) -> None:
        """Build and save the chunks and index."""
        self.average_length()

        save_paths = [
            "data/processed/chunks.json",
            "data/processed/index.json"
        ]

        for path in save_paths:
            if path.endswith('chunks.json'):
                pathh = pathlib.Path(path)
                pathh.parent.mkdir(parents=True, exist_ok=True)
                with open(path, 'w') as f:
                    json.dump(self.saved_chunks, f, indent=4)
            else:
                with open(path, 'w') as f:
                    json.dump(self.words_stats, f, indent=4)
