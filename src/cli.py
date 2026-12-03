from .ingest import Ingester
from .chunking import Chunker
from .indexing import Indexer
from .retrieve import Retrieve
from .eval import Eval
from .datamodels import MinimalSearchResults, StudentSearchResults
import pathlib
import json
import time


class CLI():

    @staticmethod
    def index(max_chunk_size: int = 2000) -> None:
        ingester = Ingester("./data/raw/vllm-0.10.1")
        files = ingester.find_files()
        chunker = Chunker(files, max_chunk_size)
        docs_chunks = chunker.chunk_docs() + chunker.chunk_py()
        texts = [text['text'] for text in docs_chunks]
        indexer = Indexer(texts, docs_chunks)
        start = time.perf_counter()
        indexer.average_length()
        indexer.save_index()

    @staticmethod
    def search(query, k):
        retiever = Retrieve()
        strings = retiever.return_chunks(query, k)
        for string in strings:
            print(string['file_path'] + f" [{string['first_character_index']}:{string['last_character_index']}]")

    @staticmethod
    def search_dataset(dataset_path, k, save_directory):
        with open(dataset_path, "r") as f:
            dataset = json.load(f)

        retriever = Retrieve()
        results = []

        for question in dataset["rag_questions"]:
            result = retriever.return_chunks(question['question'], k)
            result = MinimalSearchResults(question_id=question['question_id'],
                                          question=question['question'],
                                          retrieved_sources=result)
            results.append(result)

        final_results = StudentSearchResults(
            search_results=results,
            k=k
        )
        if 'docs' in dataset_path:
            save_directory = save_directory+'/dataset_docs_search.json'
        else:
            save_directory = save_directory+'/dataset_code_search.json'
        save_path = pathlib.Path(save_directory)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_directory, "w") as f:
            json.dump(final_results.model_dump(), f, indent=4)

    @staticmethod
    def evaluate(student_search_results_path, dataset_path):
        with open(student_search_results_path) as f:
            search_output = json.load(f)
        with open(dataset_path) as f:
            ground_truth = json.load(f)
        eval = Eval()
        print(f"Recall5 -> {eval.evaluate(search_output, ground_truth):.2f}%")