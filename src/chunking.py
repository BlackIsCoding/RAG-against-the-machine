"""Split source files into chunks for indexing."""

from typing import Any, Dict, List
from .datamodels import MinimalSource
from tqdm import tqdm


class Chunker:
    """Split source files into chunks using different chunking strategies."""

    def __init__(self, files: Dict[str, List[str]],
                 max_size: int = 2000) -> None:
        """Initialize the chunker.

        Args:
            files: Dictionary containing file paths grouped by extension.
            max_size: Maximum number of characters per chunk.
        """
        self.files: Dict[str, List[str]] = files
        self.max_size: int = max_size

    def hard_size(
        self, content: str, file_path: str, offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Split content into fixed-size chunks with overlapping characters.

        Args:
            content: Text to split into chunks.
            file_path: Path of the source file.
            offset: Starting character position in the original file.

        Returns:
            A list of chunks containing their metadata and text.
        """
        max_size: int = self.max_size
        overlap: int = int(max_size * 0.2)

        chunks: List[Dict[str, Any]] = []
        start: int = 0
        while start < len(content):
            text: str = content[start:start + max_size]
            chunk: MinimalSource = MinimalSource(
                file_path=file_path,
                first_character_index=offset + start,
                last_character_index=offset + start + len(text) - 1)
            chunks.append({"chunk_infos": chunk.model_dump(), "text": text})
            start += max_size - overlap
        return chunks

    def chunk_docs(self) -> List[Dict[str, Any]]:
        """Chunk all Markdown and text files using fixed-size splitting.

        Returns:
            A list of chunks generated from Markdown and text files.
        """
        files: List[str] = self.files['txt'] + self.files['md']
        chunks: List[Dict[str, Any]] = []
        for file in tqdm(files, desc="chunking docs files"):
            with open(file) as f:
                content: str = f.read()
                chunks.extend(self.hard_size(content, file))
        return chunks

    def flush_buffer(
        self, buffer: str, file_path: str, start: int
    ) -> List[Dict[str, Any]]:
        """Convert a buffer into one or more chunks.

        Uses fixed-size splitting if the buffer exceeds the maximum size.

        Args:
            buffer: Text currently stored in the buffer.
            file_path: Path of the source file.
            start: Starting character position of the buffer.

        Returns:
            A list of chunks generated from the buffer.
        """
        if len(buffer) > self.max_size:
            return self.hard_size(buffer, file_path, start)
        chunk: MinimalSource = MinimalSource(
            file_path=file_path,
            first_character_index=start,
            last_character_index=start + len(buffer) - 1)
        return [{"chunk_infos": chunk.model_dump(), "text": buffer}]

    def structure_aware(
        self, content: str, file_path: str
    ) -> List[Dict[str, Any]]:
        """Split Python content using function and class definitions.

        Args:
            content: Python source code to split.
            file_path: Path of the source file.

        Returns:
            A list of chunks generated from the Python source code.
        """
        chunks: List[Dict[str, Any]] = []
        buffer: str = ""
        buffer_start: int = 0
        position: int = 0

        for line in content.splitlines(keepends=True):
            is_def: bool = line.startswith(("def ",
                                            "class ", "async def "))

            if is_def and buffer:
                chunks.extend(self.flush_buffer(buffer,
                                                file_path, buffer_start))
                buffer = ""
                buffer_start = position

            buffer += line
            position += len(line)

        if buffer:
            chunks.extend(self.flush_buffer(buffer, file_path, buffer_start))

        return chunks

    def chunk_py(
        self,
    ) -> List[Dict[str, Any]]:
        """Chunk all Python files using structure-aware splitting.

        Returns:
            A list of chunks generated from Python files.
        """
        files: List[str] = self.files['py']
        chunks: List[Dict[str, Any]] = []

        for file in tqdm(files, desc="chunking python files"):
            with open(file) as f:
                content: str = f.read()
            chunks.extend(self.structure_aware(content, file))

        return chunks
