
import pathlib

corpus = pathlib.Path("/home/akoudri/Projects/understood-rag-git/data/raw/vllm-0.10.1")
md = [str(file) for file in corpus.rglob("*.md") if file.is_file()]
txt = [str(file) for file in corpus.rglob("*.txt") if file.is_file()]

py = [str(file) for file in corpus.rglob("*.py") if file.is_file()]
docs = md + txt




def hard_size(content, file_path, max_size):
    overlap = int(max_size * 0.2)

    chunks = []
    start = 0
    while start < len(content):
        text = content[start: start + max_size]
        chunk = {"file_path": file_path, "first_char": start, "last_char": (start + len(max_size)) - 1}
        structured_chunk = {"chunk_infos": chunk, "text": text}
        start += max_size - overlap
    return structured_chunk

def chunk_docs(docs_files, max_size):
    chunks = []
    for file in docs_files:
        with open(file) as f:
            content = f.read()
            chunks.extend(hard_size(content, file, max_size))
    return chunks



