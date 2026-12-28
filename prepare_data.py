"""Step 3: turn OpenWebText into fixed-size token chunks and save them."""

import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

CHUNK_SIZE = 128  
N_CHUNKS = 800   
SEED = 0
OUTPUT = Path("data/tokens.pt")

if __name__ == "__main__":
    rng = random.Random(SEED)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # streaming=True reads documents as needed instead of downloading everything
    dataset = load_dataset("Skylion007/openwebtext", split="train", streaming=True)

    text_length = CHUNK_SIZE - 1  # leave room for the start token
    chunks = []

    for document in dataset:
        ids = tokenizer(document["text"], verbose=False)["input_ids"]
        if len(ids) < text_length:
            continue  # too short to fill a chunk

        # Take one random piece per document, so we cover many topics
        start = rng.randint(0, len(ids) - text_length)
        piece = ids[start : start + text_length]
        chunks.append([tokenizer.bos_token_id] + piece)

        if len(chunks) == N_CHUNKS:
            break

    tokens = torch.tensor(chunks)  # shape [800, 128]
    OUTPUT.parent.mkdir(exist_ok=True)
    torch.save(tokens, OUTPUT)

    print("Saved to:     ", OUTPUT)
    print("Shape:        ", tuple(tokens.shape))
    print("Text tokens:  ", tokens[:, 1:].numel())
    print("Example chunk:", repr(tokenizer.decode(tokens[0, 1:41])))
