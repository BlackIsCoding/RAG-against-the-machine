"""Discovery of supported source files in a repository."""

import pathlib

from typing import Dict, List


class Ingester:
    """Find supported source files inside a repository."""

    def __init__(self, reposetry: str) -> None:
        """Initialize the ingester.

        Args:
            reposetry: Path to the repository to inspect.
        """
        self.repo: pathlib.Path = pathlib.Path(reposetry)
        if not self.repo.exists():
            raise ValueError("The corpus path doesn't exist"
                             ", follow the subject's path")

    def find_md_files(self) -> List[str]:
        """Find all Markdown files in the repository.

        Returns:
            A list of paths to Markdown files.
        """
        repo: pathlib.Path = self.repo
        return [
            str(file) for file in repo.rglob("*.md") if file.is_file()
        ]

    def find_txt_files(self) -> List[str]:
        """Find all text files in the repository.

        Returns:
            A list of paths to text files.
        """
        repo: pathlib.Path = self.repo
        return [
            str(file) for file in repo.rglob("*.txt") if file.is_file()
        ]

    def find_py_files(self) -> List[str]:
        """Find all Python files in the repository.

        Returns:
            A list of paths to Python files.
        """
        repo: pathlib.Path = self.repo
        return [
            str(file) for file in repo.rglob("*.py") if file.is_file()
        ]

    def find_files(self) -> Dict[str, List[str]]:
        """Find all supported files in the repository.

        Returns:
            A dictionary grouping file paths by extension.
        """
        return {
            "py": self.find_py_files(),
            "md": self.find_md_files(),
            "txt": self.find_txt_files()
        }
