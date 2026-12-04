from transformers import AutoTokenizer, AutoModelForCausalLM

class Answer():
    def __init__(self):
        self.model_name = "Qwen/Qwen3-0.6B"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name,
                                                          torch_dtype="auto",
                                                          device_map="auto")

    def generate_answer(self, question, retrieved_sources):
        context_window = 32768
        messages: list = [
            {"role": "system",
             "content": "You do answer the questions based on the provided resources, "
             "if the answer isn't there just say that you don't have enough informations and stop, "
             f"the provided resources are : {retrieved_sources}"},

            {"role": "user",
             "content": question}
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        if inputs.shape[-1] + 250 > context_window:
            return "Context window exceeded"

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=250,
            do_sample=False
        )

        return self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[-1]:],
            skip_special_tokens=True
        ).strip()