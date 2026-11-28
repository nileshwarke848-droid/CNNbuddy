"""Dataset loaders for CNNbuddy — built-in + user files."""
import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_builtin(name: str, batch_size: int = 32, download: bool = True):
    """Return (train_loader, test_loader, num_classes, in_channels, input_size)"""
    name = name.lower()
    if name in ("mnist", "fashion"):
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)) if name == "mnist" else transforms.Normalize((0.2860,), (0.3530,)),
        ])
        cls = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
        train = cls(root="./data", train=True, download=download, transform=tf)
        test = cls(root="./data", train=False, download=download, transform=tf)
        return (
            DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(test, batch_size=batch_size),
            10, 1, 28
        )
    elif name == "cifar10":
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train = datasets.CIFAR10(root="./data", train=True, download=download, transform=tf)
        test = datasets.CIFAR10(root="./data", train=False, download=download, transform=tf)
        return (
            DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(test, batch_size=batch_size),
            10, 3, 32
        )
    else:
        raise ValueError(f"Unknown dataset: {name}. Use mnist, fashion, or cifar10.")


def scan_user_folder(folder: str):
    """Scan a user folder: subfolder name = class label."""
    classes = sorted([d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))])
    counts = {}
    total = 0
    for c in classes:
        files = [f for f in os.listdir(os.path.join(folder, c)) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
        counts[c] = len(files)
        total += len(files)
    return {"classes": classes, "counts": counts, "total": total}
