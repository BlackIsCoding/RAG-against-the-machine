from .ingest import Ingester
from .chunking import Chunker

if __name__ == "__main__":

    ingester = Ingester("./vllm-0.10.1")
    files = ingester.find_files()

    chunker = Chunker(files, 50)
    docs_chunks = chunker.chunk_docs()