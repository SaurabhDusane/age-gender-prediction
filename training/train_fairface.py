"""
Train and test one small network that estimates age group and gender from a face crop.

    pip install torch torchvision pyarrow pillow
    python training/train_fairface.py            # about 25 minutes on 4 CPU cores
    python training/train_fairface.py --eval     # only score saved weights

Data: FairFace (Karkkainen and Joo, 2021, CC BY 4.0), 97,698 face crops labelled with
gender, nine age groups and seven race groups. https://huggingface.co/datasets/HuggingFaceM4/FairFace

The official validation split is the test set and is only used for the final score. The
number of epochs is chosen on 5% of the training split. Results are written to
``training/results.json``, broken down by group, because a single accuracy figure hides
how unevenly these models work.
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import time
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

HERE = Path(__file__).resolve().parent
BASE = "https://huggingface.co/datasets/HuggingFaceM4/FairFace/resolve/main/0.25/"
FILES = {
    "train": [
        "train-00000-of-00002-d405faba4f4b9b85.parquet",
        "train-00001-of-00002-dd3cb68164727418.parquet",
    ],
    "test": ["validation-00000-of-00001-951dbd63c8724ee1.parquet"],
}
SIZE = 112
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class AgeGenderNet(nn.Module):
    """MobileNetV3 with one output per age group and one per gender."""

    def __init__(self, ages: int = 9, pretrained: bool = False):
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = mobilenet_v3_large(weights=weights)
        width = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()
        self.drop = nn.Dropout(0.2)
        self.age = nn.Linear(width, ages)
        self.gender = nn.Linear(width, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.drop(self.backbone(x))
        return self.age(features), self.gender(features)


def load(split: str, cache: Path) -> tuple[torch.Tensor, dict[str, np.ndarray], dict]:
    """Decode a split to one uint8 tensor. Label names come from the file itself."""
    images, columns = [], {"age": [], "gender": [], "race": []}
    names: dict = {}
    for name in FILES[split]:
        path = cache / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(BASE + name, partial)
            partial.rename(path)
        table = pq.read_table(path)
        info = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
        names = {c: info[c]["names"] for c in columns}
        for column in columns:
            columns[column].append(table[column].to_numpy())
        for record in table["image"]:
            picture = Image.open(io.BytesIO(record["bytes"].as_py())).convert("RGB")
            picture = picture.resize((SIZE + 16, SIZE + 16), Image.BILINEAR)
            images.append(np.asarray(picture, dtype=np.uint8))
    stacked = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    return stacked, {c: np.concatenate(v) for c, v in columns.items()}, names


def crop(batch: torch.Tensor, rng: np.random.Generator | None) -> torch.Tensor:
    """Random crop and mirror for training, centre crop otherwise."""
    top, left = (8, 8) if rng is None else rng.integers(0, 17, 2)
    batch = batch[:, :, top : top + SIZE, left : left + SIZE].float() / 255
    if rng is not None and rng.random() < 0.5:
        batch = batch.flip(3)
    return ((batch - MEAN) / STD).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(model: nn.Module, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Predicted age group and gender for each image."""
    model.eval()
    ages, genders = [], []
    for start in range(0, len(images), 256):
        age, gender = model(crop(images[start : start + 256], None))
        ages.append(age.argmax(1))
        genders.append(gender.argmax(1))
    return torch.cat(ages).numpy(), torch.cat(genders).numpy()


def interval(correct: np.ndarray) -> list[float]:
    """95% bootstrap interval for an accuracy."""
    rng = np.random.default_rng(0)
    draws = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(1000)]
    return [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])]


def report(age: np.ndarray, gender: np.ndarray, labels: dict, names: dict) -> dict:
    """Overall scores, simple baselines, and scores for each group."""
    gender_ok, age_ok = gender == labels["gender"], age == labels["age"]
    near = np.abs(age - labels["age"]) <= 1

    def share(mask: np.ndarray, value: np.ndarray) -> float:
        return round(float(value[mask].mean()), 4)

    everyone = np.ones(len(age), dtype=bool)
    groups = {}
    for r, race in enumerate(names["race"]):
        for g, sex in enumerate(names["gender"]):
            mask = (labels["race"] == r) & (labels["gender"] == g)
            groups[f"{race}, {sex}"] = {
                "faces": int(mask.sum()),
                "gender_accuracy": share(mask, gender_ok),
                "age_group_accuracy": share(mask, age_ok),
            }
    by_age = {
        bracket: {
            "faces": int((labels["age"] == a).sum()),
            "gender_accuracy": share(labels["age"] == a, gender_ok),
            "age_group_accuracy": share(labels["age"] == a, age_ok),
        }
        for a, bracket in enumerate(names["age"])
    }
    return {
        "faces": len(age),
        "gender_accuracy": share(everyone, gender_ok),
        "gender_accuracy_95ci": interval(gender_ok),
        "age_group_accuracy": share(everyone, age_ok),
        "age_group_accuracy_95ci": interval(age_ok),
        "age_within_one_group": share(everyone, near),
        "baseline_most_common": {
            "gender": round(float(np.bincount(labels["gender"]).max() / len(age)), 4),
            "age_group": round(float(np.bincount(labels["age"]).max() / len(age)), 4),
        },
        "by_race_and_gender": groups,
        "by_age_group": by_age,
    }


def train(args: argparse.Namespace) -> dict:
    """Train, keep the epoch that does best on the held-out 5%, and save the weights."""
    images, labels, _ = load("train", args.cache)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    order = rng.permutation(len(images))
    held, used = order[: len(order) // 20], order[len(order) // 20 :]
    age, gender = (torch.from_numpy(labels[c]).long() for c in ("age", "gender"))

    model = AgeGenderNet(pretrained=True).to(memory_format=torch.channels_last)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
    steps = args.epochs * (len(used) // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=1e-3, total_steps=steps, pct_start=0.15
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, shuffled = time.time(), rng.permutation(used)
        for start in range(0, len(used) - args.batch + 1, args.batch):
            pick = torch.from_numpy(np.sort(shuffled[start : start + args.batch]))
            age_out, gender_out = model(crop(images[pick], rng))
            loss = loss_fn(age_out, age[pick]) + loss_fn(gender_out, gender[pick])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
        age_hat, gender_hat = predict(model, images[torch.from_numpy(np.sort(held))])
        truth = np.sort(held)
        row = {
            "epoch": epoch,
            "held_out_gender": round(float((gender_hat == labels["gender"][truth]).mean()), 4),
            "held_out_age_group": round(float((age_hat == labels["age"][truth]).mean()), 4),
            "minutes": round((time.time() - started) / 60, 1),
        }
        history.append(row)
        print(row, flush=True)
        score = row["held_out_gender"] + row["held_out_age_group"]
        if score > best:
            best = score
            args.weights.parent.mkdir(parents=True, exist_ok=True)
            half = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
            torch.save(half, args.weights)
    return {"trained_on": len(used), "held_out": len(held), "history": history}


def main() -> None:
    """Train unless asked not to, then score the saved weights on the test split."""
    parser = argparse.ArgumentParser(description="Age group and gender on FairFace")
    parser.add_argument("--eval", action="store_true", help="skip training")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=HERE / "data")
    parser.add_argument("--weights", type=Path, default=HERE.parent / "models/age_gender_fairface.pth")
    args = parser.parse_args()

    out = HERE / "results.json"
    results = json.loads(out.read_text()) if args.eval and out.exists() else {}
    if not args.eval:
        results["training"] = train(args)
    model = AgeGenderNet()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    model.to(memory_format=torch.channels_last)
    images, labels, names = load("test", args.cache)
    results["test"] = report(*predict(model, images), labels, names)
    results["run"] = {
        "date": str(date.today()),
        "dataset": "FairFace (CC BY 4.0), 0.25 margin, official validation split",
        "model": f"MobileNetV3-Large, {SIZE}x{SIZE} input",
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__,
        "machine": f"{torch.get_num_threads()} CPU threads, {platform.machine()}",
    }
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["test"], indent=2))


if __name__ == "__main__":
    main()
