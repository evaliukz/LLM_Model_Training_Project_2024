from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class Generator:
    def __init__(self, model_path="./mistral-lora-finetune"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", trust_remote_code=True)
        self.model.eval()

    def generate_answer(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                top_p=0.9,
                temperature=0.7
            )
        return self.tokenizer.decode(output[0], skip_special_tokens=True)
