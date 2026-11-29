import pathlib

class Ingester():
    def __init__(self, reposetry: str):
        self.repo = pathlib.Path(reposetry)
    
    def find_md_files(self) -> list:
        repo = self.repo
        return [str(file) for file in repo.rglob("*.md") if file.is_file()]

    def find_txt_files(self) -> list:
        repo = self.repo
        return [str(file) for file in repo.rglob("*.txt") if file.is_file()]

    def find_py_files(self) -> list:
        repo = self.repo
        return [str(file) for file in repo.rglob("*.py") if file.is_file()]

    def find_files(self) -> dict:
        return {"py": self.find_py_files(),
                "md": self.find_md_files(),
                "txt": self.find_txt_files()}