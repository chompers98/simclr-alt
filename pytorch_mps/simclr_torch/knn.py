import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_features(encoder, loader, device):
    encoder.eval()
    feats, labels = [], []
    for x, y in loader:
        feats.append(encoder(x.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def knn_accuracy(train_f, train_y, test_f, test_y, k=200, t=0.1, num_classes=10):
    """Weighted cosine kNN (monitoring metric only, not the official eval)."""
    train_f, test_f = F.normalize(train_f, dim=1), F.normalize(test_f, dim=1)
    correct = 0
    for i in range(0, len(test_f), 1000):
        sim = test_f[i:i + 1000] @ train_f.T
        w, idx = sim.topk(k, dim=1)
        w = (w / t).exp()
        votes = torch.zeros(len(w), num_classes).scatter_add_(1, train_y[idx], w)
        correct += (votes.argmax(1) == test_y[i:i + 1000]).sum().item()
    return correct / len(test_f)
