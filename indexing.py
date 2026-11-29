import Stemmer
import bm25s
import math


class Indexer():
    def __init__(self, chunks, save_path):
        self.chunks = chunks
        self.words_stats = self.tokenize_chunks()
        self.save_path = save_path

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

    def count_df(self):
        initial_stats = self.words_stats
        for word in initial_stats:
            initial_stats[word]['df'] = sum(word in chunk for chunk in self.chunks)
        return initial_stats

    def count_tf(self):
        initial_stats = self.count_df()
        for word in initial_stats:
            if initial_stats[word]['df'] > 0:
                for i, chunk in enumerate(self.chunks):
                    if word in chunk:
                        initial_stats[word]['apperance'].append({"chunk": i, 
                                                                 "tf":chunk.count(word)})
        return initial_stats

    def count_idf(self):
        stats = self.count_tf()
        for word in stats:
            df = stats[word]['df']
            stats[word]['idf'] = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
        return stats

    def average_length(self):
        stats = self.count_idf()
        lenght = 0
        for chunk in self.chunks:
            lenght += len(chunk)
        avgdl = lenght / len(self.chunks) if len(self.chunks) else 0
        stats['average_lenght'] = avgdl
        stats['total_documents'] = len(self.chunks)
        return stats

    def save_index(self):
        pass




i = Indexer(['wow man greaat john', ' this john', "The players are playing football"])
print(i.average_length())