import math


def scaled_lr(base_lr, batch_size, scaling="linear"):
    if scaling == "linear":
        return base_lr * batch_size / 256.0
    if scaling == "sqrt":
        return base_lr * math.sqrt(batch_size)
    raise ValueError(scaling)


def lr_at_step(step, base_lr, batch_size, total_steps, warmup_steps, scaling="linear"):
    """Official learning_rate_schedule: linear warmup (step/warmup * lr), then cosine to 0."""
    peak = scaled_lr(base_lr, batch_size, scaling)
    if warmup_steps and step < warmup_steps:
        return step / warmup_steps * peak
    decay_steps = max(total_steps - warmup_steps, 1)
    t = min(step - warmup_steps, decay_steps)
    return peak * 0.5 * (1.0 + math.cos(math.pi * t / decay_steps))
