# Language Model from Scratch

A small GPT-style language model built from the ground up, from a byte-level BPE tokenizer to a Transformer that writes short stories. Everything here is implemented by hand in PyTorch, without `nn.Linear`, `nn.Embedding`, PyTorch's built-in optimizers, or any pretrained components.

Project built to develop an understanding of language models at a deeper level: data-curation, data pipeline, python functions, maths, tensors, resource allocation, and scripting to tie it all together. 

---

## Sample output

From the final model (40k steps, validation loss 1.46), prompt `"Once upon a time"`, temperature 0.3, top-p 0.9:

> Once upon a time, there was a little girl named Lucy. She loved to play with her toys and have fun with her friends. One day, Lucy found a big box in her room. She was very excited and wanted to see what was inside.
>
> Lucy tried to open the box, but it was too hard. She asked her big brother, Tom, to help her. Tom was strong and could open the box. They both tried and tried, but the box did not open. They were sad because they could not open it.
>
> Then, Lucy had an idea. She said, "Let's ask our friend, the wise owl, for help." The wise owl agreed, and they went to the wise owl. The owl told them, "I can help you open the box." Lucy and Tom were happy. They opened the box and found a big, shiny key. They learned that when you help others, you can make them happy too.

---

## What I built

**Tokenizer**
- Byte-level BPE trainer: GPT-2 regex pre-tokenization, special-token handling, deterministic tie-breaking
- `Tokenizer` class with `encode`, `decode`, and a streaming `encode_iterable`
- Trained a 10,000-token vocabulary on TinyStories
- Trained a 32,000-token vocabulary on OpenWebText

**Model** (decoder-only Transformer, pre-norm)
- `Linear` and `Embedding` layers with custom initialization
- RMSNorm, SwiGLU feed-forward, rotary position embeddings (RoPE)
- Causal multi-head self-attention with numerically stable softmax
- Full `TransformerLM`

**Training**
- Cross-entropy loss (stable log-sum-exp form)
- AdamW optimizer, cosine learning-rate schedule with linear warmup, global gradient clipping
- Memory-mapped data loader, checkpointing (model, optimizer state, step)
- Training script with CLI config, periodic validation, TensorBoard logging, and throughput timing
- Optional TF32 and `torch.compile` speedups

**Generation**
- Autoregressive decoding with temperature scaling and top-p (nucleus) sampling

---

## Model configuration

| Setting | Value |
|---|---|
| Parameters | ~22.7M |
| Layers | 4 |
| Model dimension (`d_model`) | 512 |
| Attention heads | 16 |
| Feed-forward dimension (`d_ff`) | 1344 |
| Context length | 256 |
| Vocabulary size | 10,000 |
| RoPE θ | 10,000 |

---

## Results

All runs on TinyStories, trained on a laptop RTX 4090 (16 GB), batch size 32.

| Run | Steps | Tokens | Val loss | Perplexity | Time |
|---|---|---|---|---|---|
| Smoke test | 200 | 1.6M | 3.56 | ~35 | <1 min |
| Low-resource | 5,000 | 41M | 1.91 | ~6.7 | 25 min |
| Full | 40,000 | 328M | **1.46** | ~4.3 | 1.4 h |

![Validation loss](assets/valid_loss_40k.png)

**How output quality changed with training:**
- **200 steps:** right shape, broken grammar, mismatched names and pronouns ("a little girl named Tim... He...")
- **5,000 steps:** grammatical sentences, consistent characters, weak logic across sentences
- **40,000 steps:** coherent stories with a beginning, middle, and moral

### Throughput

| Setup | Tokens/sec | Speedup |
|---|---|---|
| Baseline (float32) | 32,807 | 1.0× |
| TF32 matmuls | 40,722 | 1.24× |
| TF32 + `torch.compile` | 64,589 | **1.97×** |

---

## Usage

Requires [uv](https://github.com/astral-sh/uv).

```bash
# Run the tests
uv run pytest

# Train
uv run python scripts/train.py --total_steps 40000 --warmup_steps 2000 --TF32 --compile \
  --checkpoint_path ./checkpoints/ts_full.pt --log_dir ./runs/ts_full

# Generate
uv run python scripts/generate.py --checkpoint_path ./checkpoints/ts_full.pt \
  --prompt "Once upon a time" --temperature 0.8 --top_p 0.9

# Watch training curves
uv run tensorboard --logdir runs
```

### Getting the data 

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```
### Encode the data

The trained tokenizers (TinyStories 10k, OpenWebText 32k) are included in `tokenizers/`, so there's no need to retrain them. Encode the text into token IDs:

```sh
uv run python scripts/encode_datasets.py
```

This writes `uint16` token arrays to `data/` (`tinystories_train.bin`, `tinystories_valid.bin`, `owt_train.bin`, `owt_valid.bin`). The OpenWebText files take much longer to encode than TinyStories.

---

## Project structure

```
cs336_basics/
  train_bpe.py       # BPE tokenizer training
  tokenizer.py       # encode / decode
  model.py           # Transformer components and TransformerLM
  nn_utils.py        # cross-entropy, gradient clipping
  optimizer.py       # AdamW, cosine schedule
  data.py            # data loader
  checkpointing.py   # save / load checkpoints
  generation.py      # temperature + top-p decoding
scripts/
  train.py           # training loop
  generate.py        # text generation from a checkpoint
  encode_datasets.py # encode a dataset
experiment_log.md    # every run: config, results, what I learned
```

---

## What's next

Experiments (learning-rate sweep, batch size, ablations: no RMSNorm, post-norm, NoPE, SiLU vs SwiGLU) and OpenWebText run. 

---

## Acknowledgments

Thank you to Stanford CS336 for the test suite, and scaffolding from https://github.com/stanford-cs336/assignment1-basics. All implementation code in `cs336_basics/` and `scripts/` is my own.
