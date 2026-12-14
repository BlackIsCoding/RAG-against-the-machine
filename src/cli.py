import json
import pathlib
from tqdm import tqdm
from typing import Any, Dict, List, Optional
from pydantic import ValidationError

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


class CLI:
    """Provide command-line operations for the RAG pipeline."""

    def __init__(self) -> None:
        """Initialize the CLI attributes."""
        self.search_file: Optional[str] = None
        self.texts: List[str] = []

    def index(self, max_chunk_size: int = 2000) -> Optional[str]:
        """Ingest, chunk, and index the source documents."""
        check_dirs: pathlib.Path = pathlib.Path("./data/raw")
        if not check_dirs.exists():
            return (
                "Expected data/raw to exist. "
                "If not, create it and put the corpus in it."
            )
        if isinstance(max_chunk_size, bool):
            return "provide a value to max_chunk_size , boolean declined"
        if max_chunk_size <= 0 or max_chunk_size > 2000:
            return "max_chunk_size must be 0 < max_chunk_size <= 2000"
        try:
            ingester: Ingester = Ingester("./data/raw")
        except ValueError as e:
            return str(e)

        files: Dict[str, List[str]] = ingester.find_files()
        empty_files: bool = all(
            not files[files_type] for files_type in files
        )
        if empty_files:
            return "no .py / .md / .txt files found"

        chunker: Chunker = Chunker(files, max_chunk_size)
        docs_chunks: List[Dict[str, Any]] = (
            chunker.chunk_docs() + chunker.chunk_py()
        )
        texts: List[str] = [text['text'] for text in docs_chunks]
        self.texts = texts
        indexer: Indexer = Indexer(texts, docs_chunks, max_chunk_size)
        indexer.save_index()
        return None

    @staticmethod
    def search(query: str, k: int) -> Optional[str]:
        """Retrieve and display the most relevant chunks."""
        if k <= 0 or k > 20:
            return "k must be 0 < k <= 20"
        if not query:
            return "empty query is invalid !"
        try:
            retiever: Retrieve = Retrieve()
        except json.JSONDecodeError:
            return "the index files are not respecting json format"
        except ValueError as e:
            return str(e)

        strings: List[Dict[str, Any]] = retiever.return_chunks(query, k)
        for string in strings:
            print(
                string['file_path']
                + f" [{string['first_character_index']}:"
                f"{string['last_character_index']}]"
            )
        return None

    @staticmethod
    def search_dataset(
        dataset_path: str,
        k: int,
        save_directory: str
    ) -> Optional[str]:
        """Search all questions in a RAG dataset and save the results."""
        if k <= 0 or k > 20:
            return "k must be 0 < k <= 20"
        if not pathlib.Path(dataset_path).exists():
            return "the questions file path doesn't exist"

        with open(dataset_path, "r") as f:
            try:
                data: Any = json.load(f)
                if not isinstance(data, dict):
                    return "the questions file is not a dictionary"
                dataset: RagDataset = RagDataset(
                    rag_questions=data['rag_questions']
                )
            except json.JSONDecodeError:
                return "The questions json file is malformed"
            except KeyError:
                return "the questions file is missing the 'rag_questions' key"
            except ValidationError as e:
                return str(e)
            else:
                questions: List[str] = [
                    q.question.strip() for q in dataset.rag_questions
                ]
                valid_questions: bool = all(
                    query for query in questions
                )
                if not valid_questions:
                    return (
                        "malformed questions, either empty or all whitespaced"
                    )

        try:
            retriever: Retrieve = Retrieve()
        except json.JSONDecodeError:
            return "malformed indexing files"
        except ValueError as e:
            return str(e)
        except TypeError:
            return (
                "chunks.json must be a list / index.json must be a dictionary"
            )

        results: List[MinimalSearchResults] = []

        for question in tqdm(
            dataset.rag_questions,
            desc="searching dataset questions"
        ):
            result: List[Dict[str, Any]] = retriever.return_chunks(
                question.question, k
            )
            sources: List[MinimalSource] = [
                MinimalSource(**res) for res in result
            ]
            result_obj: MinimalSearchResults = MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources
            )
            results.append(result_obj)

        final_results: StudentSearchResults = StudentSearchResults(
            search_results=results,
            k=k
        )
        if 'dataset_docs_' in dataset_path:
            save_directory += '/dataset_docs_' + dataset_path.split(
                'dataset_docs_')[1]
        elif 'dataset_code_' in dataset_path:
            save_directory += '/dataset_code_' + dataset_path.split(
                'dataset_code_')[1]
        else:
            save_directory += '/search_results.json'

        save_path: pathlib.Path = pathlib.Path(save_directory)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_directory, "w") as f:
            json.dump(final_results.model_dump(), f, indent=4)
        return None

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        """Evaluate the student's search results against the dataset."""
        self.search_file = student_search_results_path

        with open(student_search_results_path) as f:
            search_output: Any = json.load(f)

        with open(dataset_path) as f:
            ground_truth: Any = json.load(f)

        eval: Eval = Eval()
        print(
            f"Recall5 -> {eval.evaluate(search_output, ground_truth):.2f}%"
        )

    def answer(self, query: str, k: int) -> Optional[str]:
        """Generate and display an answer to a user query."""
        if k <= 0 or k > 20:
            return "k must be 0 > k <= 20"
        str_q: str = query.strip()
        if not str_q:
            return "invalid query"
        try:
            retriever: Retrieve = Retrieve()
        except json.JSONDecodeError:
            return "malformed indexing files"
        except ValueError as e:
            return str(e)
        except TypeError:
            return (
                "chunks.json must be a list / index.json must be a dictionary"
            )

        chunks_text: List[Dict[str, Any]] = retriever.return_chunks_text(
            query, k
        )
        texts: List[str] = [chunk['text'] for chunk in chunks_text]

        if not texts:
            return "no informations found"

        generator: Answer = Answer()
        print(generator.generate_answer(query, texts))
        return None

    @staticmethod
    def answer_dataset(
        student_search_results_path: str,
        save_directory: str
    ) -> Optional[str]:
        """Generate answers for a dataset of previously retrieved questions."""
        student_path: pathlib.Path = pathlib.Path(student_search_results_path)
        if not student_path.exists():
            return "the student search path doesn't exist"

        with open(student_search_results_path) as f:
            try:
                search_output: Any = json.load(f)
                if not isinstance(search_output, dict):
                    return (
                        "the search results file content must be a dictionary"
                    )
            except json.JSONDecodeError:
                return "the search results file is malformed json file"

        try:
            k: int = search_output['k']
            search_output = search_output['search_results']
            questions: List[str] = [
                q['question'].strip() for q in search_output
            ]
            valid: bool = all(q for q in questions)
            if not valid:
                return "invalid questions either empty or all whitespaced"
        except KeyError:
            return (
                "the search results file is missing one of the "
                "k / search_results keys"
            )

        retriever: Retrieve = Retrieve()
        generator: Answer = Answer()
        answer_to_dump: StudentSearchResultsAndAnswer = (
            StudentSearchResultsAndAnswer(
                search_results=[],
                k=k
            )
        )

        for question_result in tqdm(search_output):
            question: str = question_result['question']
            chunks_text: List[Dict[str, Any]] = (
                retriever.return_chunks_text(question, k)
            )
            texts: List[str] = [chunk['text'] for chunk in chunks_text]

            if not texts:
                answer: str = "No informations provided"
            else:
                answer = generator.generate_answer(question, texts)

            question_result['answer'] = answer

            result: MinimalAnswer = MinimalAnswer(
                question_id=question_result['question_id'],
                question=question,
                retrieved_sources=question_result['retrieved_sources'],
                answer=answer
            )
            answer_to_dump.search_results.append(result)
        scoop: str = ''
        if 'dataset_docs_' in student_search_results_path:
            scoop = student_search_results_path.split('dataset_docs_')[1]
            save_directory += '/dataset_docs_' + scoop
        elif 'dataset_code_' in student_search_results_path:
            scoop = student_search_results_path.split('dataset_code_')[1]
            save_directory += '/dataset_code_' + scoop
        else:
            save_directory += '/answers.json'

        save: pathlib.Path = pathlib.Path(save_directory)
        save.parent.mkdir(parents=True, exist_ok=True)

        with open(save_directory, 'w') as f:
            json.dump(answer_to_dump.model_dump(), f, indent=4)
        return None

    @staticmethod
    def manuel() -> str:
        command: List[str] = [
            'Man to follow :',
            (
                'source redirect.sh (for redirecting heavy size things '
                'to goinfre)'
            ),
            'uv run python3 -m src index --max_chunk_size <int>',
            'uv run python3 -m src search <query> --k <int>',
            (
                'uv run python3 -m src search_dataset --dataset_path <path> '
                '--k <int> --save_directory <dir>'
            ),
            'uv run python3 -m src answer <query> --k <int>',
            (
                'uv run python3 -m src answer_dataset '
                '--student_search_results_path <path> --save_directory <dir>'
            ),
            (
                'uv run python3 -m evaluate '
                '--student_search_results_path <path> --dataset_path <path>'
            ),
        ]
        concatenate: str = '\n'.join(command)
        return concatenate
