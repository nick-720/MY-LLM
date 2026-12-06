import torch

def cross_entropy(inputs, targets):
    m = inputs.amax(dim=-1, keepdim=True)
    shifted = inputs - m
    log_sum_exp = (torch.exp(shifted).sum(dim=-1).log())
    shifted_targets = torch.gather(shifted, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    loss = log_sum_exp - shifted_targets
    return loss.mean()

def gradient_clipping(parameters, max_l2_norm):
    parameters = list(parameters)
    total = 0
    for p in parameters:
        if p.grad is not None:
            total += (p.grad ** 2).sum()
    sqrt_total = torch.sqrt(total)
    if sqrt_total > max_l2_norm:
        factor = max_l2_norm / (sqrt_total + 1e-6)
        for p in parameters:
            if p.grad is not None:
                p.grad *= factor