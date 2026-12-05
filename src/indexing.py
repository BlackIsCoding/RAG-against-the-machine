import Stemmer
import bm25s
import math
import pathlib
import json
import hashlib

class Indexer():
    def __init__(self, chunks, chunks_infos, max_size):
        self.chunks = chunks
        self.saved_chunks = chunks_infos
        self.words_stats = self.tokenize_chunks()
        self.max_size = max_size

    def reconstruct_chunks(self, tokenized):
        id_to_word = {v: k for k, v in tokenized.vocab.items()}

        chunks = []
        for chunk in tokenized.ids:
            words = [id_to_word[token_id] for token_id in chunk]
            chunks.append(words)

        return chunks

    def tokenize_chunks(self):
        chunks = self.chunks
        en_stem = Stemmer.Stemmer("english")
        tokenized = bm25s.tokenize(chunks, stemmer=en_stem)
        self.chunks = self.reconstruct_chunks(tokenized)
        words = list(set(tokenized.vocab))

        words_stats = {}
        for word in words:
            words_stats[word] = {"df":0, "apperance": []}
        return words_stats


    def count_tf_df(self):
        stats = self.words_stats

        for i, chunk in enumerate(self.chunks):
            word_counts = {}

            for word in chunk:
                word_counts[word] = word_counts.get(word, 0) + 1

            for word, tf in word_counts.items():
                stats[word]["df"] += 1
                stats[word]["apperance"].append({
                    "chunk": i,
                    "tf": tf
                })
        return stats


    def count_idf(self):
        stats = self.count_tf_df()
        for word in stats:
            df = stats[word]['df']
            stats[word]['idf'] = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
        print("idf done")
        return stats

    def average_length(self):
        stats = self.count_idf()
        lenght = 0
        for chunk in self.chunks:
            lenght += len(chunk)
        avgdl = lenght / len(self.chunks) if len(self.chunks) else 0

        document_lengths = []
        for chunk in self.chunks:
            document_lengths.append(len(chunk))

        stats["document_lengths"] = document_lengths
        stats['average_lenght'] = avgdl
        stats['total_documents'] = len(self.chunks)
        self.words_stats = stats
        return stats

    def save_index(self):
        if self.corpus_changed():
            print("first run or index changed")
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
                    stats = self.words_stats.copy()
                    stats['hash_number'] = self.get_corpus_hash()
                    with open(path, 'w') as f:
                        json.dump(stats, f, indent=4)
        else:
            print("loading cache")
            self.load_index()

    def get_corpus_hash(self):
        texts = [chunk['text'] for chunk in self.saved_chunks]
        corpus = json.dumps({
            "texts": texts,
            "max_size": self.max_size
        })
        return hashlib.sha256(corpus.encode()).hexdigest()

    def corpus_changed(self):
        index_path = pathlib.Path("data/processed/index.json")
        chunks_path = pathlib.Path("data/processed/chunks.json")
        if not index_path.exists() or not chunks_path.exists():
            return True
        with open(index_path, "r") as f:
            saved_hash = json.load(f)["hash_number"]
        return saved_hash != self.get_corpus_hash()

    def load_index(self):
        with open("data/processed/chunks.json", "r") as f:
            self.saved_chunks = json.load(f)

        with open("data/processed/index.json", "r") as f:
            self.words_stats = json.load(f)