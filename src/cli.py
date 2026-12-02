from .ingest import Ingester
from .chunking import Chunker
from .indexing import Indexer
from .retrieve import Retrieve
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
        save_directory = save_directory+'/dataset_docs_public.json'
        save_path = pathlib.Path(save_directory)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_directory, "w") as f:
            json.dump(final_results.model_dump(), f, indent=4)




    @staticmethod
    def benchmark(ground_truth_path, student_results_path, k=None):

        with open(ground_truth_path, "r") as f:
            ground_truth = json.load(f)

        with open(student_results_path, "r") as f:
            student_results = json.load(f)

        if k is None:
            k = student_results["k"]

        student_map = {
            result["question_id"]: result["retrieved_sources"][:k]
            for result in student_results["search_results"]
        }

        total_recall = 0
        evaluated_questions = 0

        for question in ground_truth["rag_questions"]:

            if not question.get("is_valid", True):
                continue

            question_id = question["question_id"]
            correct_sources = question["sources"]
            retrieved_sources = student_map.get(question_id, [])

            if not correct_sources:
                continue

            found = 0
            failed_sources = []

            for correct in correct_sources:

                matched = False
                best_iou = 0
                best_file_match = False

                for retrieved in retrieved_sources:

                    if correct["file_path"] != retrieved["file_path"]:
                        continue

                    best_file_match = True

                    intersection = max(
                        0,
                        min(correct["last_character_index"],
                            retrieved["last_character_index"])
                        - max(correct["first_character_index"],
                            retrieved["first_character_index"]) + 1
                    )

                    union = (
                        max(correct["last_character_index"],
                            retrieved["last_character_index"])
                        - min(correct["first_character_index"],
                            retrieved["first_character_index"]) + 1
                    )

                    iou = intersection / union if union > 0 else 0
                    best_iou = max(best_iou, iou)

                    if iou >= 0.05:
                        matched = True
                        break

                if matched:
                    found += 1
                else:
                    failed_sources.append({
                        "file_path": correct["file_path"],
                        "range": (
                            correct["first_character_index"],
                            correct["last_character_index"]
                        ),
                        "reason": (
                            f"Wrong range (best IoU: {best_iou:.4f})"
                            if best_file_match
                            else "File not retrieved"
                        )
                    })

            recall = found / len(correct_sources)
            total_recall += recall
            evaluated_questions += 1

            if failed_sources:
                print(f"\nQuestion: {question_id}")
                print(f"Recall: {found}/{len(correct_sources)}")

                for source in failed_sources:
                    print(f"  Failed: {source['file_path']}")
                    print(f"  Range: {source['range']}")
                    print(f"  Reason: {source['reason']}")

        final_recall = (
            total_recall / evaluated_questions
            if evaluated_questions > 0 else 0
        )

        print(f"\nRecall@{k}: {final_recall:.2%}")
        print(f"Evaluated questions: {evaluated_questions}")
