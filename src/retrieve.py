import json
import Stemmer
import bm25s

class Retrieve():
    def __init__(self):
        self.index = self.load_index()

    @staticmethod
    def load_index():
        with open("data/processed/index.json", "r") as f:
            index_save = json.load(f)
        with open("data/processed/chunks.json", "r") as f:
            chunks_save = json.load(f)
        return index_save, chunks_save

    @staticmethod
    def calculate_bm25(idf, tf, doc_len, avg_len):
        k1, b = 1.5, 0.75
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * (doc_len / avg_len))
        return idf * (numerator / denominator)

    @staticmethod
    def return_topk(scores, top_k):
        topk_chunks = sorted(scores, key=scores.get, reverse=True)[:top_k]
        results = {}
        for id in topk_chunks:
            results[id] = scores[id]
        return results

    def lexical_search(self, query: str, k: int):
        en_stem = Stemmer.Stemmer("english")
        tokenized_query = bm25s.tokenize(query, stemmer=en_stem)
        query_words = list(set(tokenized_query.vocab))
        index_save, _ = self.index

        scores = {}

        for word in query_words:
            if word not in index_save:
                continue

            word_info = index_save[word]

            for chunk in word_info['apperance']:
                chunk_id = chunk['chunk']
                chunk_tf = chunk['tf']

                score = self.calculate_bm25(
                    word_info['idf'],
                    chunk_tf,
                    index_save['document_lengths'][chunk_id],
                    index_save['average_lenght']
                )

                if chunk_id not in scores:
                    scores[chunk_id] = 0

                scores[chunk_id] += score
        return self.return_topk(scores, k)

    def return_chunks(self, query, k):
        topk_chunks = list(self.lexical_search(query, k))
        saved_chunks = self.index[1]
        strings = []
        
        for id in topk_chunks:
            chunk_path = saved_chunks[id]['chunk_infos']['file_path']
            first_char, last_char = saved_chunks[id]['chunk_infos']['first_character_index'], saved_chunks[id]['chunk_infos']['last_character_index']
            strings.append({
                "file_path": chunk_path,
                "first_character_index": first_char,
                "last_character_index": last_char
            })
        
        return strings

    def return_chunks_text(self, query, k):
        topk_chunks = list(self.lexical_search(query, k))
        saved_chunks = self.index[1]
        strings = []
        
        for id in topk_chunks:
            chunk_path = saved_chunks[id]['chunk_infos']['file_path']
            first_char, last_char = saved_chunks[id]['chunk_infos']['first_character_index'], saved_chunks[id]['chunk_infos']['last_character_index']
            text = saved_chunks[id]['text']
            strings.append({
                "file_path": chunk_path,
                "first_character_index": first_char,
                "last_character_index": last_char,
                "text": text
            })
        
        return strings