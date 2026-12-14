"""Answer generation with a Qwen language model."""

from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.tokenization_utils_base import BatchEncoding
from typing import Any, cast


class Answer:
    """Generate answers using the Qwen language model and retrieved sources."""

    def __init__(self) -> None:
        """Initialize the tokenizer and language model.

        Loads the Qwen3-0.6B tokenizer and model from Hugging Face.
        """
        self.model_name: str = "Qwen/Qwen3-0.6B"
        self.tokenizer: Any = AutoTokenizer.from_pretrained(self.model_name)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="auto"
        )

    def generate_answer(
        self,
        question: str,
        retrieved_sources: list[Any]
    ) -> str:
        """Generate an answer based on the retrieved sources.

        Args:
            question: The user's question.
            retrieved_sources: Resources retrieved by the RAG pipeline.

        Returns:
            The generated answer, or a context-window error message.
        """
        context_window: int = 32768
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You do answer the questions"
                    "based on the provided resources, "
                    "if the answer isn't there return 'no infromations found'"
                    "even if the questions are straight forward"
                    "don't have enough informations and stop, "
                    f"the provided resources are : {retrieved_sources}"
                )
            },
            {
                "role": "user",
                "content": question
            }
        ]
        inputs: BatchEncoding = cast(
            BatchEncoding,
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True
            )
        ).to(self.model.device)

        if inputs['input_ids'].shape[-1] + 250 > context_window:
            return "Context window exceeded"

        outputs: Any = cast(Any, self.model).generate(
            **inputs,
            max_new_tokens=250,
            do_sample=False
        )

        return cast(
            str,
            self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[-1]:],
                skip_special_tokens=True
            )
        ).strip()
