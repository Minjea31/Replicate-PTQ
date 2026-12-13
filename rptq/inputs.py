"""Pinned checkpoints, evaluation corpora, and held-out text activations."""

from hashlib import sha256
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
import pyarrow.parquet as pq
import torch

from .paths import ASSETS, CACHE


QWEN = {
    "qwen15": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "qwen05": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
}
META = {
    "mistral": (
        "mistralai/Mistral-7B-v0.1",
        "27d67f1b5f57dc0953326b2601d68371d40ea8da",
    ),
    **QWEN,
}
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
STORY_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
WINDOW = 256


def where(name):
    model, revision = META[name]
    local = ASSETS / name
    if (local / "config.json").is_file():
        return local
    return Path(
        snapshot_download(
            model,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
        )
    )


def corpus(split):
    file = hf_hub_download(
        "Salesforce/wikitext",
        f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=WIKI_REVISION,
    )
    return "\n\n".join(pq.read_table(file, columns=["text"])["text"].to_pylist())


def stories():
    local = CACHE / "TinyStories-valid.txt"
    if local.is_file():
        return local.read_text()
    return Path(
        hf_hub_download(
            "roneneldan/TinyStories",
            "TinyStories-valid.txt",
            repo_type="dataset",
            revision=STORY_REVISION,
        )
    ).read_text()


def sample_windows(text, tokenizer, count, seed, exclude=()):
    ids = tokenizer(
        text, add_special_tokens=False, verbose=False, return_attention_mask=False
    )["input_ids"]
    width = len(ids) // WINDOW
    allowed = np.setdiff1d(
        np.arange(width, dtype=np.int64), np.asarray(exclude, dtype=np.int64)
    )
    chosen = np.random.default_rng(seed).choice(allowed, count, replace=False)
    windows = torch.tensor(ids[: width * WINDOW], dtype=torch.long).reshape(
        width, WINDOW
    )
    return (
        windows[chosen],
        chosen.tolist(),
        sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest(),
    )
