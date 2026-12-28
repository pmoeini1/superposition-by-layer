"""Step 4: measure SAE features at every layer, keeping only running totals."""

import json
from pathlib import Path

import torch

from load_model import load_model, load_sae

LAYERS = range(12)
BATCH_SIZE = 8         # chunks per batch
CHECKPOINT_EVERY = 10  
OUTPUT_DIR = Path("results")


def effective_features(totals):
    """exp(entropy) of each feature's share of the total activation."""
    p = totals / totals.sum()
    p = p[p > 0]  # avoid log(0)
    return torch.exp(-(p * p.log()).sum()).item()


def fast_decode(sae, acts):
    """Same result as sae.decode(acts), but skips the features that are zero."""
    return torch.sparse.mm(acts.to_sparse_csr(), sae.W_dec) + sae.b_dec


class LayerStats:
    """Running totals for one layer."""

    def __init__(self, d_sae, d_model):
        # float64 keeps long sums accurate
        self.totals = torch.zeros(d_sae, dtype=torch.float64)  # activation per feature
        self.n_active = 0    # active features, summed over tokens
        self.n_tokens = 0
        self.error = 0.0     # squared reconstruction error
        self.x_sum = torch.zeros(d_model, dtype=torch.float64)
        self.x_sq_sum = 0.0
        self.history = []

    def update(self, x, acts, x_hat):
        self.totals += acts.sum(dim=0)
        self.n_active += (acts > 0).sum().item()
        self.n_tokens += len(x)
        self.error += ((x - x_hat) ** 2).sum().item()
        self.x_sum += x.sum(dim=0)
        self.x_sq_sum += (x**2).sum().item()

    def summary(self):
        # Same as sum((x - mean)^2), but computed from running totals
        spread = self.x_sq_sum - (self.x_sum**2).sum().item() / self.n_tokens
        return {
            "tokens": self.n_tokens,
            "effective_features": effective_features(self.totals),
            "unique_features": (self.totals > 0).sum().item(),
            "l0": self.n_active / self.n_tokens,
            "explained_variance": 1 - self.error / spread,
        }


def measure(tokens, model, saes):
    """Run every chunk through GPT-2 once, and through the SAE at each layer."""
    hooks = {layer: sae.cfg.metadata.hook_name for layer, sae in saes.items()}
    stats = {
        layer: LayerStats(sae.cfg.d_sae, sae.cfg.d_in) for layer, sae in saes.items()
    }
    batches = tokens.split(BATCH_SIZE)

    with torch.no_grad():
        for i, batch in enumerate(batches, start=1):
            _, cache = model.run_with_cache(
                batch,
                names_filter=list(hooks.values()),  # keep only what the SAEs read
                stop_at_layer=model.cfg.n_layers,   # skip predicting the next word
            )

            for layer, sae in saes.items():
                x = cache[hooks[layer]][:, 1:]  # skip the start token
                x = x.flatten(0, 1)             # [chunks, 127, 768] -> [tokens, 768]
                acts = sae.encode(x)
                stats[layer].update(x, acts, fast_decode(sae, acts))

            if i % CHECKPOINT_EVERY == 0 or i == len(batches):
                for s in stats.values():
                    s.history.append(s.summary())
                print(f"batch {i}/{len(batches)}", flush=True)

    return stats


if __name__ == "__main__":
    tokens = torch.load("data/tokens.pt")
    saes = {layer: load_sae(layer) for layer in LAYERS}
    model = load_model(saes[0])

    stats = measure(tokens, model, saes)

    OUTPUT_DIR.mkdir(exist_ok=True)
    history = {layer: s.history for layer, s in stats.items()}
    (OUTPUT_DIR / "results.json").write_text(json.dumps(history, indent=2))
    torch.save({layer: s.totals for layer, s in stats.items()}, OUTPUT_DIR / "totals.pt")

    print("\nlayer  effective  unique     L0  explained variance")
    for layer, s in stats.items():
        r = s.history[-1]
        print(
            f"{layer:5}  {r['effective_features']:9.0f}  {r['unique_features']:6}"
            f"  {r['l0']:5.1f}  {r['explained_variance']:18.3f}"
        )
