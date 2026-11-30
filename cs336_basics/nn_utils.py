import torch

def cross_entropy(inputs, targets):
    m = inputs.amax(dim=-1, keepdim=True)
    shifted = inputs - m
    log_sum_exp = (torch.exp(shifted).sum(dim=-1).log())
    shifted_targets = torch.gather(shifted, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    loss = log_sum_exp - shifted_targets
    return loss.mean()