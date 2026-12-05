from .ingest import Ingester
from .chunking import Chunker
from .indexing import Indexer
from .retrieve import Retrieve
from .eval import Eval
from .generate import Answer
from .datamodels import MinimalSearchResults, StudentSearchResults
from .semantic import Semantic
from .hybrid import Hybrid
import pathlib
import json
import time


class CLI():
    def __init__(self):
        self.search_file = None

    def index(self, max_chunk_size: int = 2000) -> None:
        ingester = Ingester("./data/raw/vllm-0.10.1")
        files = ingester.find_files()
        chunker = Chunker(files, max_chunk_size)
        docs_chunks = chunker.chunk_docs() + chunker.chunk_py()
        texts = [text['text'] for text in docs_chunks]
        self.texts = texts
        indexer = Indexer(texts, docs_chunks, max_chunk_size)
        indexer.save_index()


    def vector_index(self, max_chunk_size=2000):
        ingester = Ingester("./data/raw/vllm-0.10.1")
        files = ingester.find_files()
        chunker = Chunker(files, max_chunk_size)
        docs_chunks = chunker.chunk_docs() + chunker.chunk_py()
        texts = [chunk['text'] for chunk in docs_chunks]
        semantic = Semantic(texts, max_chunk_size)
        semantic.save_index()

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

    def semantic_search(self, query, k):
        with open("data/processed/chunks.json") as f:
            chunks = json.load(f)
        texts = [text['text'] for text in chunks]
        sem = Semantic(texts)
        ids = list(sem.semantic_search(query, k))
        for id in ids:
            infos = chunks[id]['chunk_infos']
            print(infos['file_path'] + f" [{infos['first_character_index']}:{infos['last_character_index']}]")
        

    def hybrid_search(self, query, k):
        with open("data/processed/chunks.json") as f:
            chunks = json.load(f)
        texts = [text['text'] for text in chunks]
        hybr = Hybrid(texts)
        chunks_ids = hybr.hybrid_ranking(query, k)

        for id in chunks_ids:
            infos = chunks[id]['chunk_infos']
            print(infos['file_path'] + f" [{infos['first_character_index']}:{infos['last_character_index']}]")



    def evaluate(self, student_search_results_path, dataset_path):
        self.search_file = student_search_results_path
        with open(student_search_results_path) as f:
            search_output = json.load(f)
        with open(dataset_path) as f:
            ground_truth = json.load(f)
        eval = Eval()
        print(f"Recall5 -> {eval.evaluate(search_output, ground_truth):.2f}%")


    def answer(self, query, k):
        retriever = Retrieve()
        chunks_text = retriever.return_chunks_text(query, k)
        texts = [chunk['text'] for chunk in chunks_text]
        if not texts:
            print("no informations found")
            exit(1)

        generator = Answer()
        print(generator.generate_answer(query, texts))

    @staticmethod
    def answer_dataset(student_search_results_path, save_directory):
        with open(student_search_results_path) as f:
            search_output = json.load(f)
        k = search_output['k']
        search_output = search_output['search_results']
        retriever = Retrieve()
        generator = Answer()
        answer_to_dump = {"search_results": [], "k": k}

        for question_result in search_output:
            question = question_result['question']
            chunks_text = retriever.return_chunks_text(question, k)
            texts = [chunk['text'] for chunk in chunks_text]
            if not texts:
                answer = "No informations provided"
            else:
                answer = generator.generate_answer(question, texts)
            question_result['answer'] = answer
            answer_to_dump['search_results'].append(question_result)

        save_directory = save_directory + '/answers.json'
        save = pathlib.Path(save_directory)
        save.parent.mkdir(parents=True, exist_ok=True)
        with open(save_directory, 'w') as f:
            json.dump(answer_to_dump, f)