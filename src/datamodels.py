from pydantic import BaseModel
from typing import List

class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int

class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]

class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int