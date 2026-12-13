from .cli import CLI
import fire
import sys

if __name__ == "__main__":
    try:
        supported_operations = ['index', 'search', 'search_dataset',
        'answer', 'answer_dataset', 'evaluate', 'manuel']
        if len(sys.argv) < 2 or sys.argv[1] not in supported_operations:
            print("operation to perform is missing")
            exit(1)
        fire.Fire(CLI)
    except Exception as e:
        print("An error happened:", e)
