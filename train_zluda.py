import json
import torch
from pathlib import Path
from torch.utils.data import Dataset as TorchDataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

DATASET_PATH = 'data/datasets/sft.jsonl'
BASE_MODEL = 'HuggingFaceTB/SmolLM-360M'
OUTPUT_DIR = 'data/models/smollm-360m-buildmc-zluda'
MAX_SEQ_LENGTH = 512
LORA_RANK = 8
LORA_ALPHA = 16
LEARNING_RATE = 2.0e-4
NUM_EPOCHS = 3
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4

print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))

print(f'[train_zluda] loading base model {BASE_MODEL}')
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
model = model.to('cuda')
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

print(f'[train_zluda] loading dataset {DATASET_PATH}')
examples = []
with open(DATASET_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            examples.append(json.loads(line))
        except json.JSONDecodeError:
            continue

if len(examples) < 10:
    print('[train_zluda] not enough training examples')
    exit(1)
print(f'[train_zluda] {len(examples)} examples loaded')

class SFTDataset(TorchDataset):
    def __init__(self, examples, tokenizer, max_seq_length):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        if hasattr(self.tokenizer, 'apply_chat_template') and self.tokenizer.chat_template is not None:
            text = self.tokenizer.apply_chat_template(ex['messages'], tokenize=False, add_generation_prompt=False)
        else:
            text = '\n'.join(f"{m['role']}: {m['content']}" for m in ex['messages'])
        tokenized = self.tokenizer(text, truncation=True, max_length=self.max_seq_length, padding='max_length')
        return {
            'input_ids': torch.tensor(tokenized['input_ids']),
            'attention_mask': torch.tensor(tokenized['attention_mask']),
            'labels': torch.tensor(tokenized['input_ids']),
        }

dataset = SFTDataset(examples, tokenizer, MAX_SEQ_LENGTH)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

out = Path(OUTPUT_DIR)
out.mkdir(parents=True, exist_ok=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
model.train()

print('[train_zluda] starting ZLUDA training')
for epoch in range(NUM_EPOCHS):
    total_loss = 0.0
    steps = 0
    optimizer.zero_grad()
    for i, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to('cuda')
        attention_mask = batch['attention_mask']
        labels = batch['labels'].clone()
        labels[attention_mask == 0] = -100
        labels = labels.to('cuda')

        outputs = model(input_ids=input_ids, attention_mask=attention_mask.to('cuda'), labels=labels)
        loss = outputs.loss / GRADIENT_ACCUMULATION_STEPS
        loss.backward()

        total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
        steps += 1

        if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()

        if steps % 10 == 0:
            print(f'[train_zluda] epoch {epoch+1}/{NUM_EPOCHS} step {steps} loss {total_loss / steps:.4f}')

    optimizer.step()
    optimizer.zero_grad()
    print(f'[train_zluda] epoch {epoch+1}/{NUM_EPOCHS} finished, avg loss {total_loss / steps:.4f}')

adapter_dir = out / 'adapter'
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print(f'[train_zluda] LoRA adapter saved to {adapter_dir}')
