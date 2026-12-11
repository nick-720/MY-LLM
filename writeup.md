chr(0)
print(chr(0))
"this is a test" + chr(0) + "string"
print("this is a test" + chr(0) + "string")


## unicode1

### A: What Unicode character does chr(0) return?
    a "null" character
### B: How does its repr differ from its printed form? You've seen this distinction before, on day one.
    the repr shows the null character. the printed form is an invisible character.
## C: What happens when this character occurs in text? Compare lines 3 and 4 closely. What's in the string, versus what you see?
    if I don't use print it displays the null character. If it's contained in a print statement it becomes invisible. the null character is always there, it's just hidden with a print statement. 

## unicode2

### A: Why train on UTF-8 rather than UTF-16 or UTF-32?
    UTF-8 uses fewer bytes for english text. a byte level tokenizer would use far too many tokens for UTF-16 and UTF-32 because english encodings use padding bytes between characters. However, UTF-16  can be more token efficient for some foreign languages, while UTF-32 can never since it spends four bytes per character.
### B: The broken decoder. Find the input that breaks this function: 
###    def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
###        return "".join([bytes([b]).decode("utf-8") for b in bytestring])
    decode_utf8_bytes_to_str_wrong("héllo".encode("utf-8")) breaks the function because the function treats every character as one byte. and in this case, é is more than one byte.

# C: try b'\xa9\xc3'.decode("utf-8") and work out why the same two bytes are valid in one order and garbage in the other.
    b'\xa9\xc3' doesn't work because certain bytes have certain roles in sequences. 0xa9 can't start a sequence in UTF-8, 0xc3 can. 0xc3 is a start byte so it will be invalid if there's no subsequent bytes. 


## BPE Training on TinyStories (train_bpe_tinystories)
### A: How much time and memory did training take? What is the longest token in the vocabulary? Does it make sense?
Training took 61 seconds and peaked at about 7.8 GB of memory. Longest vocab token is b' accomplishment', which makes sense because BPE merges the most frequent pairs, and stories often end with phrases like 'a sense of accomplishment.'
### B: Profile your code. What part of the tokenizer training process takes the most time?
Merging takes the most time, about 35 seconds, roughly 35% more than parallelized pre-tokenization at 26 seconds. 

## BPE Training on OpenWebText (train_bpe_expts_owt)
### A: What is the longest token in the vocabulary? Does it make sense?
The longest token is 'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ', which makes sense because of mojibake, a common phenomenon in scraped web text: characters like é become two characters if encoded with UTF-8 and decoded with Latin-1. When this happens repeatedly, you can get long sequences of those new characters, and the BPE tokenizer packs those sequences into a token because of their frequency.
### B: Compare and contrast the tokenizer that you get training on TinyStories versus OpenWebText.
TinyStories shares 72% of its learned tokens with OWT and TinyStories-only tokens are mostly friendly/casual since they come from children's stories, while OWT-only tokens are highly technical because they are scraped from general web text (tech, news, science, gaming, etc.). TinyStories has approx 60,000 distinct pre-tokens, and OWT has 6.6 million which explains why it has a broader vocabulary (junk included).

## Tokenizer Experiments
### (a) Sample 10 documents from TinyStories and OpenWebText. Using your previously-trained
### TinyStories and OpenWebText tokenizers (10K and 32K vocabulary size, respectively),
### encode these sampled documents into integer IDs. What is each tokenizer’s compression ratio
### (bytes/token)?
From each validation file, I split on `<|endoftext|>` and kept `docs[1:11]` (skipping the first piece in case it was cut off), and then dividing once the total encoded bytes across all documents by its total tokens generated we get the following results.
TinyStories compression ratio: 4.03
OpenWebText compression ratio: 4.51

### (b) What happens if you tokenize your OpenWebText sample with the TinyStories tokenizer?
### Compare the compression ratio and/or qualitatively describe what happens.
Tokenizing OWT through TinyStories tokenizer results in a lower compression ratio (4.51 vs. 3.44 = ~30% more tokens). This is because TinyStories never learned the words from OWT so the TinyStories tokenizer has to build more tokens from the OWT words, and because there are fewer merges to use.
### (c) Estimate the throughput of your tokenizer (e.g., in bytes/second). How long would it take to
### tokenize the Pile dataset (825GB of text)?
Approximately 1.76 days: tested throughput on 10MB of OWT_valid on owt_vocab and owt_merges and got 5,411,000 bytes/second, scaling up to 825GB @ the same throughput gets us to 1.76 days. This assumes throughput stays constant. Heaps' law suggests are larger run would be somewhat faster, while the Pile's more varied sources could slow it down.

### (d) Using your TinyStories and OpenWebText tokenizers, encode the respective training and
### development datasets into a sequence of integer token IDs. We’ll use this later to train our
### language model. We recommend serializing the token IDs as a NumPy array of datatype
### uint16. Why is uint16 an appropriate choice?
uint16 is appropriate because our largest ID is 31,999 (32k tokens in OWT vocab, 10k in TS vocab), and uint16 holds ~65.5k values. uint8 would be far too small (256 values) and the other alternative int64 holds more than enough, but each id would be 8 bytes so the file size would be unnecessarily large (21.6GB with int64 vs. 5.4GB with uint16 on OWT training set)

## Transformer LM Resource Accounting
### (a) Consider a GPT-2 XL-sized model using our assignment architecture, which has the following configuration:
### vocab_size: 50,257
### context_length: 1,024
### num_layers: 48
### d_model: 1,600
### num_heads: 25
### d_ff: 4,288 (the nearest multiple of 64 to 8/3×1,600)
### Suppose we constructed our model using this configuration. How many trainable parameters would our model have? Assuming each parameter is represented using single-precision floating point, how much memory is required to just load this model?
Using total parameters ≈ 12 × L × d² + (V × d): 1.64 Billion Parameters. We'd need 6.6GB to load the weights (1,640,452,800 parameters × 4 bytes each ≈ 6.6 GB) 
### (b) Identify the matrix multiplies required to complete a forward pass of our GPT-2 XL-shaped model. How many FLOPs do these matrix multiplies require in total? Assume that our input sequence has context_length tokens.

### Deliverable: A list of matrix multiplies (with descriptions), and the total number of FLOPs required.
- proj = 4 * 2 * seq * d_model ** 2 (Q, K, V and output projections per block)
- scores = 2 * (seq ** 2) * d_model (attention scores per block)
- mix = 2 * (seq ** 2) * d_model (weights x values per block)
- ffn = 3 * 2 * seq * d_model * d_ff (feed-forward W1, W2, W3 per block)
- block = proj + scores + mix + ffn (every above matmul put together for a block... not a matmul itself though)
- lm_head = 2 * seq * d_model * vocab_size (LM head matmul)
- total = num_layers * block + lm_head
Total is approx. 3.5 trillion FLOPs (3,516,769,894,400). Sized used: seq = 1,024, d_model = 1,600, d_ff = 4,288, num_layers = 48. 
## (c) Based on your analysis above, which parts of the model require the most FLOPs?
The feed-forward (MLP) dominates at about 58%, the attention projections come second at about 29%, and the score and mix steps and LM head are each only around 5%. 
## (d) Repeat your analysis with GPT-2 small (12 layers, 768 d_model, 12 heads), GPT-2 medium (24 layers, 1024 d_model, 16 heads), and GPT-2 large (36 layers, 1280 d_model, 20 heads). As the model size increases, which parts of the Transformer LM take up proportionally more or less of the total FLOPs?

## Deliverable: For each model, provide a breakdown of model components and its associated FLOPs (as a proportion of the total FLOPs required for a forward pass). In addition, provide a one-to-two sentence description of how varying the model size changes the proportional FLOPs of each component.
           small   medium   large   XL
proj        20%     25%     27%    29%
scores       7%      6%      5%     5%
mix          7%      6%      5%     5%
ffn         40%     50%     54%    58%
lm_head     27%     13%      7%     5%

Varying the model size changes the proportional FLOPs for each component through quadratic growth for ffn and attn projections (both sides of the weight table grow with d_model) and linear growth for the rest (there's only one d_model so any changes to it result in linear growth)

## (e) The total flops increase 38 times (the 91% grows 16 times, and the other 9% grows 256 times -- avg to 38). The relative contributions to FLOPs changes via seq (context length) where mix and scores use seq on both sides of the attention score grid (resulting in quadratic growth) while the rest of the components use seq on one side, so their growth is affected linearly by context changes. scores and mix rise from approx 9% to approx 62% of all FLOPs, overtaking the feed-forward.

## (4.2) As we will see, one of the hyperparameters that affects training the most is the learning rate. Let’s see that in practice in our toy example. Run the SGD example above with three other values for the learning rate: 1e1, 1e2, and 1e3, for just 10 training iterations. What happens with the loss for each of these learning rates? Does it decay faster, slower, or does it diverge (i.e., increase over the course of training)? Write a one-to-two sentence answer describing what each learning rate did. 
Each learning rate attempted to reduce the loss on randomly generated weights, only 1e1 and 1e2 succeeded, while 1e3 blew up (1e3 blew up because the steps were so huge that we overshot the valley and the loss kept growing). 1e1 decayed slowly, 1e2 decayed quickly after the first bounce, and 1e3 diverged into explosive growth.

## AdamW Accounting
### (a) Let us compute how much memory and compute running AdamW requires. Assume we are using float32 for every tensor.
-Parameters: 4P
-Gradients: 4P
-Optimizer state: 8P
-WHERE P = L(12*D_MODEL^2 + 2D_MODEL) + D_MODEL + 2(V * D_MODEL)
-Activations: 4(L((56/3)BTD_MODEL + 2BHT^2) + BTD_MODEL + 2BTV)
-Total: 16P + 4(L((56/3)BTD_MODEL + 2BHT^2) + BTD_MODEL + 2BTV)
### (b) Instantiate your answer for a GPT-2 XL-shaped model to get an expression that only depends on the batch_size. What is the maximum batch size you can use and still fit within 80GB memory?
### Deliverable: An expression that looks like 𝑎⋅batch_size+𝑏 for numerical values 𝑎,𝑏, and a number representing the maximum batch size.
GPT-2 XL: V = 50,257, T = 1,024, L = 48, d_model = 1,600, h = 25

Model states (parameters + gradients + optimizer state = 16P bytes):
- P = L(12·d_model² + 2·d_model) + d_model + 2·V·d_model
- P = 48(30,723,200) + 1,600 + 160,822,400 = 1,635,537,600
- 16P = 26,168,601,600 bytes ≈ 26.17 GB

Activations (bytes):
- 4·[L((56/3)·B·T·d_model + 2·B·h·T²) + B·T·d_model + 2·B·T·V]
- = 4·[48(30,583,467B + 52,428,800B) + 1,638,400B + 102,926,336B]
- = 4·[3,984,588,800B + 104,564,736B]
- = 16,356,614,144·B bytes ≈ 16.36 GB·B

Total: ≈ 16.36 GB · batch_size + 26.17 GB

Max batch size in 80 GB: (80 − 26.17) / 16.36 ≈ 3.29 → 3

About 16.36 GB * Batch Size + 26.17 GB. The biggest batch size that fits is 3. 

### (c) How many FLOPs does running one step of AdamW take?
### Deliverable: An algebraic expression, with a brief justification.
14P. Weight decay: 2, m: 3, v: 4, update: 5 -> 5 + 4 + 3 + 2 = 14 FLOPs per Parameter. 14P is tiny next to forward and backward passes, which cost thousands of FLOPs per parameter per step. So the optimizer step is cheap in compute... the real cost is the memory for m and v. 

### (d) Model FLOPs utilization (MFU) is defined as the ratio of observed throughput (tokens per second) relative to the hardware’s theoretical peak FLOP throughput [A. Chowdhery et al., 2022]. An NVIDIA H100 GPU has a theoretical peak of 495 teraFLOP/s for “float32” (actually TensorFloat-32, which in reality is “bfloat19”) operations. Assuming you are able to get 50% MFU, how long would it take to train a GPT-2 XL for 400K steps and a batch size of 1024 on a single H100? Following J. Kaplan et al. [25] and J. Hoffmann et al. [26], assume that the backward pass has twice the FLOPs of the forward pass.
###  Deliverable: The number of hours training would take, with a brief justification.
Approx 4,850 hours (approx 202 days)
10.56 trillion per sequence: Forward pass: 3.52 TFLOPs + 2x backward
times 1024 for a step: 1,024 sequences per step (batch size)
times 400,000 steps
divided by 247.5 trillion per second (H100 GPU theoretical peak is 495 TFLOPs, and assuming 50% MFU we get 247.5)

## Generate
### Using your decoder and your trained checkpoint, report the text generated by your model. You may need to manipulate decoder parameters (temperature, top-p, etc.) to get fluent outputs.
### Deliverable: Text dump of at least 256 tokens of text (or until the first <|endoftext|> token), and a brief comment on the fluency of this output and at least two factors which affect how good or bad this output is.
Sample (40k steps, val loss 1.46, temp 0.3, top-p 0.9)
```text
Prompt:Once upon a time 
Response:, there was a little girl named Lucy. She loved to play with her toys and have fun with her friends. One day, Lucy found a big box in her room. She was very excited and wanted to see what was inside.
Lucy tried to open the box, but it was too hard. She asked her big brother, Tom, to help her. Tom was strong and could open the box. They both tried and tried, but the box did not open. They were sad because they could not open it.
Then, Lucy had an idea. She said, "Let's ask our friend, the wise owl, for help." The wise owl agreed, and they went to the wise owl. The owl told them, "I can help you open the box." Lucy and Tom were happy. They opened the box and found a big, shiny key. They learned thatwhen you help others, you can make them happy too.
```

**Factors:** 
- Training: 40k training steps (tokens processed 327,680,000) gave the training loop more opportunities to decrease the loss (1.46 @ 40k, 1.91 @ 5k, 3.56 @ 200) 
- Prompt: The prompt "Once upon a time" matches the content of the training data and the prompt "The quest for good explanations" is nowhere in the training data so the model struggled to generate a good story from it (tested on 5k)
- Temperature: temperature (0.3) sharpens the distribution of possible next-tokens so top-p set is smaller and only the likely tokens get picked, leading to more structured output; temperature 1.5 (on the 40k model) created run on word fragments that were completely incoherent. 

**Fluency:**
- Good: Grammatical throughout, consistent characters, a clear story arc with a moral.
- Weak: repetition ("the wise owl" three times) and logic slip ("Tom was strong and could open the box. They both tried and tried, but the box did not open")