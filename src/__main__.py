from .ingest import Ingester
from .chunking import Chunker
from .indexing import Indexer

if __name__ == "__main__":

    ingester = Ingester("./vllm-0.10.1")
    files = ingester.find_files()

    chunker = Chunker(files, 2000)
    docs_chunks = chunker.chunk_docs()

    texts = [text['text'] for text in docs_chunks]
    indexer = Indexer(texts, docs_chunks)
    indexer.average_length()
    indexer.save_index()
    #push