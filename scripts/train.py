import torch
import numpy as np
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import cross_entropy, gradient_clipping
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule
from cs336_basics.data import load_data

def evaluate(model, data, num_batches):
    with torch.no_grad():
        total = 0
        for i in range(num_batches):
            inputs, targets = load_data(dataset=data, batch_size=batch_size, context_length=context_length, device=device)
            logits = model(inputs)
            loss = cross_entropy(logits, targets)
            total += loss.item()
    return total / num_batches

# Data and device
train_path = "./data/tinystories_train.bin"
valid_path = "./data/tinystories_valid.bin"
device = "cuda"

# Model settings
vocab_size = 10000
context_length = 256
d_model = 512
num_layers = 4
num_heads = 16
d_ff = 1344
rope_theta = 10000

# Training settings
batch_size = 32
total_steps = 200
max_lr = 3e-4
min_lr = 3e-5
warmup_steps = 20
max_grad_norm = 1.0

# Evaluation settings
eval_interval = 50
eval_batches = 10

train_data = np.memmap(train_path, dtype="uint16", mode="r")
valid_data = np.memmap(valid_path, dtype="uint16", mode="r")

model = TransformerLM(vocab_size=vocab_size, context_length=context_length, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta, device=device)

optimizer = AdamW(model.parameters(), lr=max_lr, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8)

for step in range(total_steps):
    inputs, targets = load_data(dataset=train_data, batch_size=batch_size, context_length=context_length, device=device)
    optimizer.zero_grad()
    logits = model(inputs)
    loss = cross_entropy(logits, targets)
    loss.backward()
    gradient_clipping(model.parameters(), max_grad_norm)
    lr = get_lr_cosine_schedule(it=step, max_learning_rate=max_lr, min_learning_rate=min_lr, warmup_iters=warmup_steps, cosine_cycle_iters=total_steps)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    if step % 10 == 0:
        print(f'{step}, {loss.item()}, {lr}')
    if step % eval_interval == 0:
        val_loss = evaluate(model, valid_data, eval_batches)
        print(f"Validation loss: {val_loss}")