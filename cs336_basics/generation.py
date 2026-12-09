import torch
from cs336_basics.model import softmax

def generate(model, prompt_ids, eos_id, context_length=256, max_new_tokens=500, temperature=0.8, top_p=0.9):
    with torch.no_grad():
        device = next(model.parameters()).device
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        for _ in range(max_new_tokens):
            logits = model(x[:, -(context_length):])
            next_logits = logits[:, -1]
            probs = softmax(next_logits / temperature, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            before = cumulative - sorted_probs
            keep = before < top_p
            filtered = sorted_probs * keep
            new_probs = filtered / filtered.sum(dim=-1, keepdim=True)
            choice = torch.multinomial(new_probs, num_samples=1)
            next_id = torch.gather(sorted_idx, dim=-1, index=choice)
            if next_id.item() == eos_id:
                break
            x = torch.cat([x, next_id], -1)
        return x[0][len(prompt_ids):].tolist()
            