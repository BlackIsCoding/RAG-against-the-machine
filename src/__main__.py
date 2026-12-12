from .cli import CLI
import fire

if __name__ == "__main__":
    try:
        fire.Fire(CLI)
    except Exception as e:
        print("An error happened:", e)
