"""Fixed CPU-only DDP worker used by the opt-in LAN training coordinator.

This module accepts a private JSON config file created by lan_training.py. It
never evaluates Python from another computer. Run only through the coordinator.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import timedelta


def _emit(event: dict) -> None:
    print(json.dumps(event, ensure_ascii=False), flush=True)


def _datasets(name: str, root: str):
    import torch
    from torchvision import datasets, transforms
    if name == "mnist":
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        cls = datasets.MNIST; channels = 1; size = 28
    elif name == "fashion":
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
        cls = datasets.FashionMNIST; channels = 1; size = 28
    elif name == "cifar10":
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        cls = datasets.CIFAR10; channels = 3; size = 32
    else:
        raise ValueError("Only MNIST, Fashion-MNIST, and CIFAR-10 can be used in this first version.")
    train = cls(root=root, train=True, download=True, transform=transform)
    test = cls(root=root, train=False, download=True, transform=transform)
    return train, test, channels, size


def run(config: dict) -> int:
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    from .model import build_model
    from .lan_model import PREPROCESSING_IDS

    rank = int(config["rank"]); world_size = int(config["world_size"])
    if not 0 <= rank < world_size or world_size < 2:
        raise ValueError("The coordinator gave this computer an invalid rank.")
    master_addr = str(config["master_addr"])
    master_host = f"[{master_addr}]" if ":" in master_addr else master_addr
    init_method = f"tcp://{master_host}:{int(config['master_port'])}"
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size,
                            timeout=timedelta(minutes=5))
    try:
        torch.manual_seed(1234)
        from .paths import data_path
        train_set, test_set, channels, input_size = _datasets(config["dataset"], data_path("lan-training"))
        sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=1234)
        batch_size = int(config["batchSize"])
        train_loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler,
                                  drop_last=True, num_workers=0)
        model = build_model(config["layers"], num_classes=10, in_channels=channels, input_size=input_size).to("cpu")
        ddp_model = DistributedDataParallel(model)
        criterion = nn.CrossEntropyLoss()
        if config["optimizer"] == "adam":
            optimizer = torch.optim.Adam(ddp_model.parameters(), lr=float(config["learningRate"]))
        else:
            optimizer = torch.optim.SGD(ddp_model.parameters(), lr=float(config["learningRate"]), momentum=0.9)
        _emit({"type": "log", "message": f"Connected {world_size} computers. Training on CPU with {sum(p.numel() for p in model.parameters()):,} parameters."})
        for epoch in range(1, int(config["epochs"]) + 1):
            sampler.set_epoch(epoch)
            ddp_model.train()
            loss_total = 0.0; correct = 0; seen = 0
            for images, labels in train_loader:
                images, labels = images.to("cpu"), labels.to("cpu")
                optimizer.zero_grad(set_to_none=True)
                output = ddp_model(images)
                loss = criterion(output, labels)
                loss.backward()
                optimizer.step()
                loss_total += loss.item() * labels.size(0)
                correct += (output.argmax(1) == labels).sum().item()
                seen += labels.size(0)
            totals = torch.tensor([loss_total, float(correct), float(seen)], dtype=torch.float64)
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            train_loss = float(totals[0] / totals[2])
            train_accuracy = float(totals[1] / totals[2])

            val_accuracy = torch.zeros(1, dtype=torch.float64)
            if rank == 0:
                ddp_model.module.eval()  # bypass DDP's forward-time collectives while other ranks wait
                val_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
                val_correct = 0; val_seen = 0
                with torch.no_grad():
                    for images, labels in val_loader:
                        output = ddp_model.module(images)
                        val_correct += (output.argmax(1) == labels).sum().item()
                        val_seen += labels.size(0)
                val_accuracy[0] = val_correct / max(val_seen, 1)
            dist.broadcast(val_accuracy, src=0)
            dist.barrier()
            if rank == 0:
                _emit({"type": "epoch", "point": {"epoch": epoch, "loss": round(train_loss, 5),
                       "accuracy": round(train_accuracy, 5), "valAccuracy": round(float(val_accuracy[0]), 5)}})

        if rank == 0:
            output_path = config.get("output_path")
            if output_path:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                bundle = {
                    "format": "cnnbuddy.lan-model", "version": 1,
                    "session_id": str(config["session_id"]), "dataset": config["dataset"],
                    "layers": config["layers"],
                    "model_spec": {"inputChannels": channels, "inputSize": input_size, "numClasses": 10},
                    "preprocessing": PREPROCESSING_IDS[config["dataset"]],
                    "training": {"epochs": int(config["epochs"]), "batchSize": batch_size,
                                 "learningRate": float(config["learningRate"]), "optimizer": config["optimizer"]},
                    "metrics": {"accuracy": float(train_accuracy), "valAccuracy": float(val_accuracy[0])},
                    "torch_version": str(torch.__version__),
                    "model_state_dict": {key: value.detach().cpu() for key, value in ddp_model.module.state_dict().items()},
                }
                torch.save(bundle, output_path)
            weights_hash = None
            if output_path and os.path.exists(output_path):
                with open(output_path, "rb") as fh:
                    weights_hash = hashlib.sha256(fh.read()).hexdigest()
            _emit({"type": "done", "accuracy": round(float(val_accuracy[0]), 5),
                   "valAccuracy": round(float(val_accuracy[0]), 5),
                   "saved": bool(output_path), "weightsHash": weights_hash})
        dist.barrier()
        return 0
    except Exception as exc:
        _emit({"type": "error", "message": str(exc)[:500]})
        raise
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def main() -> int:
    if len(sys.argv) != 2:
        print("This worker is started by CNNbuddy's LAN training coordinator.", file=sys.stderr)
        return 2
    try:
        with open(sys.argv[1], "r", encoding="utf-8") as file:
            config = json.load(file)
        return run(config)
    except Exception as exc:
        _emit({"type": "error", "message": str(exc)[:500]})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
