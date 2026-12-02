from .datamodels import MinimalSource

class Chunker():
    def __init__(self, files: dict, max_size: int = 2000):
        self.files = files
        self.max_size = max_size

    def hard_size(self, content: str, file_path: str, offset: int = 0) -> list:
        max_size = self.max_size
        if max_size <= 0:
            raise ValueError("The max chunk size must be a positive integer !")
        overlap = int(max_size * 0.2)

        chunks = []
        start = 0
        while start < len(content):
            text = content[start:start + max_size]
            chunk = MinimalSource(file_path=file_path,
                                  first_character_index=offset + start,
                                  last_character_index=offset + start + len(text) - 1)
            chunks.append({"chunk_infos": chunk.model_dump(), "text": text})
            start += max_size - overlap
        return chunks

    def chunk_docs(self):
        files = self.files['txt'] + self.files['md']
        chunks = []
        for file in files:
            with open(file) as f:
                content = f.read()
                chunks.extend(self.hard_size(content, file))
        return chunks



    def flush_buffer(self, buffer: str, file_path: str, start: int) -> list:
        if len(buffer) > self.max_size:
            return self.hard_size(buffer, file_path, start)
        chunk: MinimalSource = MinimalSource(
            file_path=file_path,
            first_character_index=start,
            last_character_index=start + len(buffer) - 1)
        return [{"chunk_infos": chunk.model_dump(), "text": buffer}]

    def structure_aware(self, content: str, file_path: str) -> list:
        chunks: list = []
        buffer: str = ""
        buffer_start: int = 0
        position: int = 0
        prev_decorator: bool = False

        for line in content.splitlines(keepends=True):
            is_decorator: bool = line.startswith("@")
            is_def: bool = line.startswith(("def ", "class ", "async def "))

            if (is_def or is_decorator) and not prev_decorator and buffer:
                chunks.extend(self.flush_buffer(buffer, file_path, buffer_start))
                buffer = ""
                buffer_start = position

            buffer += line
            position += len(line)
            prev_decorator = is_decorator

        if buffer:
            chunks.extend(self.flush_buffer(buffer, file_path, buffer_start))
        return chunks

    def chunk_py(self) -> list:
        files: list = self.files['py']
        chunks: list = []
        for file in files:
            with open(file) as f:
                content: str = f.read()
            chunks.extend(self.structure_aware(content, file))
        return chunks