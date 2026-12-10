
import json
import pathlib
from typing import List, Optional

from .ingest import Ingester
from .chunking import Chunker
from .indexing import Indexer
from .retrieve import Retrieve
from .eval import Eval
from .generate import Answer
from .datamodels import (
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalAnswer,
    RagDataset,
    MinimalSource
)
from .semantic import Semantic
from .hybrid import Hybrid


class CLI:
    """Provide command-line operations for the RAG pipeline."""

    def __init__(self) -> None:
        """Initialize the CLI attributes.

        Args:
            None

        Returns:
            None
        """
        self.search_file: Optional[str] = None
        self.texts: List[str]

    def index(self, max_chunk_size: int = 2000) -> None:
        """Ingest, chunk, and index the source documents.

        Args:
            max_chunk_size: Maximum size of each document chunk.

        Returns:
            None
        """
        ingester = Ingester("./data/raw/vllm-0.10.1")
        files = ingester.find_files()
        chunker = Chunker(files, max_chunk_size)
        docs_chunks = chunker.chunk_docs() + chunker.chunk_py()
        texts = [text['text'] for text in docs_chunks]
        self.texts = texts
        indexer = Indexer(texts, docs_chunks, max_chunk_size)
        indexer.save_index()

    def vector_index(self, max_chunk_size: int = 2000) -> None:
        """Create and save the semantic vector index.

        Args:
            max_chunk_size: Maximum size of each document chunk.

        Returns:
            None
        """
        ingester = Ingester("./data/raw/vllm-0.10.1")
        files = ingester.find_files()
        chunker = Chunker(files, max_chunk_size)
        docs_chunks = chunker.chunk_docs() + chunker.chunk_py()
        texts = [chunk['text'] for chunk in docs_chunks]
        semantic = Semantic(texts, max_chunk_size)
        semantic.save_index()

    @staticmethod
    def search(query: str, k: int) -> None:
        """Retrieve and display the most relevant chunks.

        Args:
            query: User's search query.
            k: Number of chunks to retrieve.

        Returns:
            None
        """
        retiever = Retrieve()
        strings = retiever.return_chunks(query, k)
        for string in strings:
            print(
                string['file_path']
                + f" [{string['first_character_index']}:"
                f"{string['last_character_index']}]"
            )

    @staticmethod
    def search_dataset(
        dataset_path: str,
        k: int,
        save_directory: str
    ) -> None:
        """Search all questions in a RAG dataset and save the results.

        Args:
            dataset_path: Path to the input RAG dataset.
            k: Number of chunks to retrieve per question.
            save_directory: Directory where search results are saved.

        Returns:
            None
        """
        with open(dataset_path, "r") as f:
            data = json.load(f)
            dataset = RagDataset(rag_questions=data['rag_questions'])

        retriever = Retrieve()
        results: list = []

        for question in dataset.rag_questions:
            result = retriever.return_chunks(question.question, k)
            sources: list[MinimalSource] = [
                MinimalSource(**res) for res in result]
            result_obj = MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources
            )
            results.append(result_obj)

        final_results = StudentSearchResults(
            search_results=results,
            k=k
        )
        if 'docs' in dataset_path:
            save_directory = save_directory + '/dataset_docs_search.json'
        else:
            save_directory = save_directory + '/dataset_code_search.json'

        save_path = pathlib.Path(save_directory)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_directory, "w") as f:
            json.dump(final_results.model_dump(), f, indent=4)

    def semantic_search(self, query: str, k: int) -> None:
        """Retrieve and display chunks using semantic similarity.

        Args:
            query: User's search query.
            k: Number of chunks to retrieve.

        Returns:
            None
        """
        with open("data/processed/chunks.json") as f:
            chunks = json.load(f)

        texts = [text['text'] for text in chunks]
        sem = Semantic(texts, 2000)
        ids = list(sem.semantic_search(query, k))

        for id in ids:
            infos = chunks[id]['chunk_infos']
            print(
                infos['file_path']
                + f" [{infos['first_character_index']}:"
                f"{infos['last_character_index']}]"
            )

    def hybrid_search(self, query: str, k: int) -> None:
        """Retrieve and display chunks using hybrid ranking.

        Args:
            query: User's search query.
            k: Number of chunks to retrieve.

        Returns:
            None
        """
        with open("data/processed/chunks.json") as f:
            chunks = json.load(f)

        texts = [text['text'] for text in chunks]
        hybr = Hybrid(texts)
        chunks_ids = hybr.hybrid_ranking(query, k)

        for id in chunks_ids:
            infos = chunks[id]['chunk_infos']
            print(
                infos['file_path']
                + f" [{infos['first_character_index']}:"
                f"{infos['last_character_index']}]"
            )

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        """Evaluate the student's search results against the dataset.

        Args:
            student_search_results_path: Path to the student's search output.
            dataset_path: Path to the ground-truth dataset.

        Returns:
            None
        """
        self.search_file = student_search_results_path

        with open(student_search_results_path) as f:
            search_output = json.load(f)

        with open(dataset_path) as f:
            ground_truth = json.load(f)

        eval = Eval()
        print(f"Recall5 -> {eval.evaluate(search_output, ground_truth):.2f}%")

    def answer(self, query: str, k: int) -> None:
        """Generate and display an answer to a user query.

        Args:
            query: User's question.
            k: Number of chunks to retrieve as context.

        Returns:
            None
        """
        retriever = Retrieve()
        chunks_text = retriever.return_chunks_text(query, k)
        texts = [chunk['text'] for chunk in chunks_text]

        if not texts:
            print("no informations found")
            exit(1)

        generator = Answer()
        print(generator.generate_answer(query, texts))

    @staticmethod
    def answer_dataset(
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        """Generate answers for a dataset of previously retrieved questions.

        Args:
            student_search_results_path: Path to the search results JSON file.
            save_directory: Directory where generated answers are saved.

        Returns:
            None
        """
        with open(student_search_results_path) as f:
            search_output = json.load(f)

        k = search_output['k']
        search_output = search_output['search_results']

        retriever = Retrieve()
        generator = Answer()
        answer_to_dump = StudentSearchResultsAndAnswer(
            search_results=[],
            k=k
        )

        for question_result in search_output:
            question = question_result['question']
            chunks_text = retriever.return_chunks_text(question, k)
            texts = [chunk['text'] for chunk in chunks_text]

            if not texts:
                answer = "No informations provided"
            else:
                answer = generator.generate_answer(question, texts)

            question_result['answer'] = answer

            result = MinimalAnswer(
                question_id=question_result['question_id'],
                question=question,
                retrieved_sources=question_result['retrieved_sources'],
                answer=answer
            )
            answer_to_dump.search_results.append(result)

        save_directory = save_directory + '/answers.json'
        save = pathlib.Path(save_directory)
        save.parent.mkdir(parents=True, exist_ok=True)

        with open(save_directory, 'w') as f:
            json.dump(answer_to_dump.model_dump(), f, indent=4)
