import torch
from cs336_basics.model import TransformerLM
from cs336_basics.generation import generate
from cs336_basics.tokenizer import Tokenizer
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, default="cuda", help="PyTorch device: 'cuda', 'cpu', or 'mps'")
parser.add_argument("--vocab_size", type=int, default=10000, help="Number of token IDs; must match the tokenizer (10000 TinyStories, 32000 OWT)")
parser.add_argument("--context_length", type=int, default=256, help="Tokens per training window; also RoPE's max position")
parser.add_argument("--d_model", type=int, default=512, help="Number of dimensions per token")
parser.add_argument("--num_layers", type=int, default=4, help="Number of transformer model blocks")
parser.add_argument("--num_heads", type=int, default=16, help="Number of heads in attention sub-layer; d_model must divide evenly by num_heads")
parser.add_argument("--d_ff", type=int, default=1344, help="Size of MLP projection sub-layer; should be 8/3 * d_model rounded to multiple of 64 (Happy GPU number)")
parser.add_argument("--rope_theta", type=float, default=10000, help="RoPE base; sets the range of rotation speeds across pairs (bigger = longer reach)")

parser.add_argument("--checkpoint_path", type=str, default="./checkpoints/ts_train.pt", help="Path to checkpoint data output (.pt) to load")

parser.add_argument("--prompt", type=str, default="Once upon a time", help="Input prompt to run through generate")

parser.add_argument("--temperature", type=float, default=0.8, help="Temperature for generation")
parser.add_argument("--top_p", type=float, default=0.9, help="Top-p for generation")

args = parser.parse_args()

device = args.device
vocab_size = args.vocab_size
context_length = args.context_length
d_model = args.d_model
num_layers = args.num_layers
num_heads = args.num_heads
d_ff = args.d_ff
rope_theta = args.rope_theta
temperature = args.temperature
top_p = args.top_p
checkpoint_path = args.checkpoint_path

prompt = args.prompt

model = TransformerLM(vocab_size=vocab_size, context_length=context_length, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta, device=device)

vocab_filepath = "./tokenizers/tinystories_vocab.pkl"
merges_filepath = "./tokenizers/tinystories_merges.pkl"
tokenizer = Tokenizer.from_files(vocab_filepath, merges_filepath, special_tokens=['<|endoftext|>'])
eos_id = tokenizer.encode(tokenizer.special_tokens[0])[0]

prompt_ids = tokenizer.encode(prompt)

cp_source = torch.load(checkpoint_path)
model.load_state_dict(cp_source["model"])

completion = tokenizer.decode(generate(model, prompt_ids, eos_id, context_length=context_length, temperature=temperature, top_p=top_p))

print(f"Prompt:{prompt} \nResponse:{completion}")