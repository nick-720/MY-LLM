# Experiment log

## 2026-12-09 — 200-step smoke run
- Config: train.py defaults (d_model 512, 4 layers, 16 heads, d_ff 1344, batch 32, context 256, max_lr 3e-4, warmup 20)
- Change / why: first end-to-end test of the training script
- Final val loss: 3.56 (perplexity ≈ 35)
- Samples (prompt "Once upon a time", temp 0.8, top-p 0.9):
```text
Once upon a time, there was a little boy named Spot. She wanted to play with her toys, and Sue!
```

```text
Once upon a time, there was a little girl named Tim. Tim loved to play with him with the fountain. He thought for a tree and had a big red car.
```

```text
Once upon a time, there was a little girl named Tim. She loved to play with her new, a little girl named Lily. Tim had a deep tree.
They played together in the family. She had a big tree with her friends. She said, "I am a small and take toys. You are okay to play with a friend, there. He was a big, big sun. Tom had a little girl named Lily.
After a small sky, "Yes, we want to play too!" The boy said, "Why are you, and you can you more for us. I found a new friend, but you can share the big one. The bird said, "I can give you are you. Do you are that?"
```
- Learned: local patterns come first. The TinyStories opening, punctuation and dialogue format are already right after 200 steps, but grammar breaks within sentences, and names and pronouns don't stay consistent across a story. Expect consistency over longer spans to improve as loss drops.

## 2026-12-10 - 500-step overfitting test on one batch
- Config: (defaults + overfit, 500 steps)
- Change / why: first test of model functionality correctness
- Final val loss: 8.27
- Final train loss: 4e-4
- Printed losses: train loss 9.26 -> 4e-4 on one fixed batch, validation 9.27 -> 5.03 (step 50) -> 8.27
- Result: passed; the pipeline can fit the data, so model, loss, backward and optimizer are wired correctly
- Learned: validation improved for ~50 steps (common words carry over), then rose as the model memorised the batch: overfitting in action

## 2026-12-10 - 5000-step run
- Config: (defaults + 5,000 steps, warmup 100 (2% of steps, per the 1-10% rule of thumb))
- Change / why: test model on a much longer run
- Final val loss: 1.907
- Final train loss: 1.86
- Result: Great final loss. Run took 25 minutes (~27k tokens/s on laptop 4090 gpu)
- Samples (temp 0.8, top-p 0.9):

Prompt: "Once upon a time"

```text
Once upon a time, there was a little girl named Lucy. She loved to explore her garden. One day, she found a tiny, broken piece of paper and started to put the paper in her garden.
As she was mixing, she saw a tiny flower on the ground. She thought, "I can make it stronger!" So, she picked it up and put it in her basket. The flower was so beautiful! Lucy was so happy to see the flower grow.
Lucy was very careful with the flower. She kept it safe and soon, the flower was gone. The flower was happy and thanked Lucy for her help. Lucy learned that it is important to always help others and be kind.
```

```text
Once upon a time, there was a little girl named Mia. She had a small pet dog named Max. Mia and Max liked to play together. They would run and jump all day long.
One day, Mia and Max were playing near a big tree. Mia and Max were very happy. They liked to play together in the park. But then, they saw a big box. The box was full of colors and sizes. Mia and Max wanted to see what was inside the box.
Mia and Max tried to open the box. But when they opened it, they saw a small, shiny shiny thing. It was a big, shiny thing. Mia and Max were very surprised. They played with the shiny thing and became best friends. From that day on, Mia and Max always played together in their park.
```

```text
Once upon a time, there was a little boy named Tim. Tim liked to play outside with his friends. One day, he saw a big tree with lots of branches. Tim wanted to climb the tree. He put on his shoes and went to the top of the tree.
Tim climbed the tree. He was very happy. He wanted to climb the tree. But, there was a big dog named Max. Max was not there. Max wanted to play too. He was scared. He thought, "Maybe I can help you."
Max took a step and pushed the tree. The tree began to shake. The tree fell down, but Max was safe. Max felt better. He and Max became good friends. They played together every day.
```

Prompt: "The quest for good explanations"

```text
The quest for good explanations. He saw a big tree and thought it would be a good place to sit. So, he closed his eyes and closed his eyes.
The j slithered away. He was happy to find a new friend. When he woke up, he saw the big tree with a big smile on his face. He thought, "I will be there to hide!" He crawled under the tree and sat down.
But then, the big tree started to shake. A big bird saw the funny bird and wanted to play too. The bird said, "Stop! That hurt!" The big bird was sad, but he didn't listen. The big bird flew away, and the big bird went away. The big bird and the big bird were very happy.
```

- Learned: More training steps leads to higher quality output; pronouns, grammar, story arc, whose-who, etc. are all better. On the off topic prompt, the overfit model fell into a word salad. The 5000 step model steered into a grammatical story because it learned general patterns in stead of memorizing. Logic across sentences is still weak. 

## 2026-12-10 - TF32 and TF32 + compile on 1000 steps
- Config: 2 runs (defaults, TF32, compile (second run), 1000 steps)
- Change / why: testing if TF32 and TF32+compile increase baseline tokens/s (32,807 @ 200 steps)
- Final val loss: TF32 2.54, TF32+compile 2.61 (diff is noise)
- Final train loss: TF32 2.58, TF32+compile 2.52 (diff is noise)
- Result: both TF32 and TF32+compile increase throughput. baseline 32,800 -> 40,722, 64,589 respectively. TF32+compile is approx. 60% faster than TF32 alone and 2x faster than baseline. 
- Learned: TF32 and compile both speedup training. compile pauses become trivial the more steps we add since the pauses stall for a fixed duration. 

## 2026-12-11 - Full TinyStories run
- Config: (defaults, 40k steps, warmup 2k steps, TF32+compile, temp 0.3 on generate call)
- Change/why: Testing model outputs given more tokens processed (327,680,000) and higher throughput with TF32+compile
- Final val loss: 1.4636
- Result: Trained in 1.41 hours @ 64,600 tok/s with no overfitting (train and val loss match). Grammatical throughout, consistent characters, a clear story arc with a moral. Weak spots include repetition ("the wise owl" three times) and logic slip ("Tom was strong and could open the box. They both tried and tried, but the box did not open")
- Sample (temp 0.3, top-p: 0.9):

Prompt: "Once upon a time"

```text
Once upon a time, there was a little girl named Lucy. She loved to play with her toys and have fun with her friends. One day, Lucy found a big box in her room. She was very excited and wanted to see what was inside.
Lucy tried to open the box, but it was too hard. She asked her big brother, Tom, to help her. Tom was strong and could open the box. They both tried and tried, but the box did not open. They were sad because they could not open it.
Then, Lucy had an idea. She said, "Let's ask our friend, the wise owl, for help." The wise owl agreed, and they went to the wise owl. The owl told them, "I can help you open the box." Lucy and Tom were happy. They opened the box and found a big, shiny key. They learned thatwhen you help others, you can make them happy too.
```

- Learned: Many factors affect the quality of the model output: Training steps, prompt choice, and temperature all can increase the quality of the output (for example, see settings used for this sample)