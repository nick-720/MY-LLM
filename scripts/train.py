import torch
import time
import numpy as np
import argparse
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import cross_entropy, gradient_clipping
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule
from cs336_basics.data import load_data
from cs336_basics.checkpointing import save_checkpoint
from torch.utils.tensorboard import SummaryWriter

def evaluate(model, data, num_batches):
    with torch.no_grad():
        total = 0
        for i in range(num_batches):
            inputs, targets = load_data(dataset=data, batch_size=batch_size, context_length=context_length, device=device)
            logits = model(inputs)
            loss = cross_entropy(logits, targets)
            total += loss.item()
    return total / num_batches

parser = argparse.ArgumentParser()
# Model args
parser.add_argument("--train_path", type=str, default="./data/tinystories_train.bin", help="Path to training token IDs (.bin, uint16)")
parser.add_argument("--valid_path", type=str, default="./data/tinystories_valid.bin", help="Path to validation token IDs (.bin, uint16)")
parser.add_argument("--device", type=str, default="cuda", help="PyTorch device: 'cuda', 'cpu', or 'mps'")
parser.add_argument("--vocab_size", type=int, default=10000, help="Number of token IDs; must match the tokenizer (10000 TinyStories, 32000 OWT)")
parser.add_argument("--context_length", type=int, default=256, help="Tokens per training window; also RoPE's max position")
parser.add_argument("--d_model", type=int, default=512, help="Number of dimensions per token")
parser.add_argument("--num_layers", type=int, default=4, help="Number of transformer model blocks")
parser.add_argument("--num_heads", type=int, default=16, help="Number of heads in attention sub-layer; d_model must divide evenly by num_heads")
parser.add_argument("--d_ff", type=int, default=1344, help="Size of MLP projection sub-layer; should be 8/3 * d_model rounded to multiple of 64 (Happy GPU number)")
parser.add_argument("--rope_theta", type=float, default=10000, help="RoPE base; sets the range of rotation speeds across pairs (bigger = longer reach)")
parser.add_argument("--overfit", action="store_true", help="Train on one fixed batch every step (sanity check); omit for normal training")
# Training args
parser.add_argument("--batch_size", type=int, default=32, help="Windows per training step; bigger = smoother gradients but more GPU memory")
parser.add_argument("--total_steps", type=int, default=200, help="Total training steps; also where cosine decay ends")
parser.add_argument("--max_lr", type=float, default=3e-4, help="Maximum learning rate; where the learning rate peaks after warm-up before cosine decay starts")
parser.add_argument("--min_lr", type=float, default=3e-5, help="Minimum learning rate; where the learning rate settles at the end of cosine decay on the last training step")
parser.add_argument("--warmup_steps", type=int, default=20, help="Learning rate warm-up steps; starts at 0, climbs to max_lr; warmup-steps typically between 1-10%% of total steps")
parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max combined length (L2 norm) of all gradients; if larger, all are scaled down to just under it")
parser.add_argument("--TF32", action="store_true", help="Set Matrix Multiplication on GPU to TF32")
parser.add_argument("--compile", action="store_true", help="Compile model before run")
# Evaluation args
parser.add_argument("--eval_interval", type=int, default=50, help="How often (steps) validation loss is computed+printed")
parser.add_argument("--eval_batches", type=int, default=10, help="How many validation batches are evaluated per check; more = steadier estimate but slower")
# Checkpoint args
parser.add_argument("--checkpoint_path", type=str, default="./checkpoints/ts_train.pt", help="Path to checkpoint data output (.pt); folder must exist, and use a new name per run to avoid overwriting")
parser.add_argument("--checkpoint_interval", type=int, default=100, help="Step frequency of checkpoint creation; every subsequent checkpoint overwrites the previous")
# Optimizer args
parser.add_argument("--weight_decay", type=float, default=0.01, help="Optimizer weight decay; slowly pulls weights toward zero: weights that get pushed away from zero the most survive the decay (λ in AdamW)")
parser.add_argument("--beta1", type=float, default=0.9, help="AdamW momentum decay (β1): share of the old gradient average kept each step")
parser.add_argument("--beta2", type=float, default=0.95, help="AdamW β2: share of the old squared-gradient average kept each step; higher = slower to react")
parser.add_argument("--eps", type=float, default=1e-8, help="AdamW ε: tiny number added to √v in the update to avoid dividing by ~0")

# Tensor writer arg
parser.add_argument("--log_dir", type=str, default="./runs/ts_test", help="Path to logged tensor numbers")

args = parser.parse_args()

# Data and device
train_path = args.train_path
valid_path = args.valid_path
device = args.device

# Model settings
vocab_size = args.vocab_size
context_length = args.context_length
d_model = args.d_model
num_layers = args.num_layers
num_heads = args.num_heads
d_ff = args.d_ff
rope_theta = args.rope_theta

# Training settings
batch_size = args.batch_size
overfit = args.overfit
total_steps = args.total_steps
max_lr = args.max_lr
min_lr = args.min_lr
warmup_steps = args.warmup_steps
max_grad_norm = args.max_grad_norm
f32 = args.TF32
use_compile = args.compile

# Evaluation settings
eval_interval = args.eval_interval
eval_batches = args.eval_batches

# Checkpoint settings
checkpoint_path = args.checkpoint_path
checkpoint_interval = args.checkpoint_interval

# Optimizer settings
weight_decay = args.weight_decay
betas = (args.beta1, args.beta2)
eps = args.eps

# Tensor writer settings
log_dir = args.log_dir

train_data = np.memmap(train_path, dtype="uint16", mode="r")
valid_data = np.memmap(valid_path, dtype="uint16", mode="r")


raw_model = TransformerLM(vocab_size=vocab_size, context_length=context_length, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta, device=device)

model = raw_model

if use_compile:
    model = torch.compile(model)

optimizer = AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay, betas=betas, eps=eps)

writer = SummaryWriter(log_dir)

start = time.perf_counter()

if f32:
    torch.set_float32_matmul_precision('high')

if overfit:
    inputs, targets = load_data(dataset=train_data, batch_size=batch_size, context_length=context_length, device=device)

for step in range(total_steps):
    if not overfit:
        inputs, targets = load_data(dataset=train_data, batch_size=batch_size, context_length=context_length, device=device)
    optimizer.zero_grad()
    logits = model(inputs)
    loss = cross_entropy(logits, targets)
    loss.backward()
    gradient_clipping(model.parameters(), max_grad_norm)
    lr = get_lr_cosine_schedule(it=step, max_learning_rate=max_lr, min_learning_rate=min_lr, warmup_iters=warmup_steps, cosine_cycle_iters=total_steps)
    writer.add_scalar("train/lr", lr, step)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    writer.add_scalar("train/loss", loss.item(), step)
    if step % 10 == 0:
        print(f'{step}, {loss.item()}, {lr}')
    if step % eval_interval == 0:
        val_loss = evaluate(model, valid_data, eval_batches)
        writer.add_scalar("valid/loss", val_loss, step)
        print(f"Validation loss: {val_loss}")
    if step > 0 and step % checkpoint_interval == 0:
        save_checkpoint(raw_model, optimizer, step, checkpoint_path)

torch.cuda.synchronize()
elapsed = time.perf_counter() - start
print(f'Total Duration:{elapsed}')
print(f'Total Tokens:{batch_size * context_length * total_steps}')
print(f'Tokens/s: {(batch_size * context_length * total_steps) / elapsed}')
final_val_loss = evaluate(model, valid_data, eval_batches)
print(f"Final validation loss: {final_val_loss}")
writer.add_scalar("valid/loss", final_val_loss, total_steps - 1)

writer.close()

save_checkpoint(raw_model, optimizer, total_steps - 1, checkpoint_path)
