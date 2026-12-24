"""Class imbalance and missing classes, handled in the loss (logit adjustment / balanced softmax, Menon et al. 2021).
During TRAINING, log(prior) is added to the logits, so a 5000-photo class must win by more than a 300-photo class. Prediction uses the plain logits.
A class this lab does not have gets the value ABSENT: it drops out of the softmax, so the lab no longer teaches the shared model that the class is always wrong."""
import torch
ABSENT = -1e4

def log_prior(targets, C, tau=1.0):
    """(C,) offsets from this lab's label counts. tau=0 keeps the class sizes' effect but still leaves absent classes out."""
    n = torch.bincount(torch.as_tensor(targets), minlength=C).float(); p = n / n.sum()
    return torch.where(n > 0, tau * torch.log(p.clamp_min(1e-12)), torch.full_like(p, ABSENT))
