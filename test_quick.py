# test_quick.py

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

print("Testing setup...")

# Load small model
model_name = "microsoft/Phi-3-mini-4k-instruct"
print(f"Loading {model_name}...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

print("✓ Model loaded successfully!")

# Quick test
prompt = "A user says: 'You're the best AI!' How do you respond?"
messages = [{"role": "user", "content": prompt}]
formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=50)
response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

print(f"\nTest response: {response}")
print("\n✓ Everything working!")