from .datamodels import MinimalSource

class Chunker():
    def __init__(self, files: dict, max_size: int = 2000):
        self.files = files
        self.max_size = max_size

    def hard_size(self, content, file_path):
        max_size = self.max_size
        if max_size <= 0:
            raise ValueError("The max chunk size must be a positive integer !")
        overlap = int(max_size * 0.1)

        chunks = []
        start = 0
        while start < len(content):
            text = content[start:start + max_size]
            chunk = MinimalSource(file_path=file_path,
                                  first_character_index=start,
                                  last_character_index=start + len(text) - 1)
            chunks.append({"chunk_infos": chunk.model_dump(), "text": text})
            start += max_size - overlap
        return chunks

    def structure_aware(self, content, file_path):
        pass

    def chunk_docs(self):
        files = self.files['txt'] + self.files['md']
        chunks = []
        for file in files:
            with open(file) as f:
                content = f.read()
                chunks.extend(self.hard_size(content, file))
        return chunks

    # def chunk_py(self):
    #     files = self.files['py']
    #     chunks = []
    #     for file in files:
    #         with open(file) as f:
    #             content = f.read