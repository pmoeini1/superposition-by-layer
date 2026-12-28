"""Step 2: check that one SAE works on real text before measuring every layer."""

import torch

from load_model import load_model, load_sae

LAYER = 6

TEXTS = [
    "The city council voted on Tuesday to repair the old bridge, which has been "
    "closed since a storm damaged it last winter. Officials said the work would "
    "take about eight months and cost less than they had first expected.",
    "If you are baking bread for the first time, start with a simple recipe. Mix "
    "the flour, water, salt and yeast, then let the dough rest for an hour. The "
    "most common mistake is adding too much flour because the dough feels sticky.",
    "Scientists have found that some birds remember where they hid their food for "
    "several months. In one experiment, researchers moved the landmarks around "
    "the hiding places, and the birds searched in the wrong spots.",
    "The team lost its third game in a row on Saturday night, and the coach did "
    "not hide his frustration. He told reporters that the defense was too slow and "
    "that several players could lose their starting positions next week.",
]

if __name__ == "__main__":
    sae = load_sae(LAYER)
    model = load_model(sae)
    hook_name = sae.cfg.metadata.hook_name

    originals = []
    rebuilts = []
    features = []

    with torch.no_grad():
        for text in TEXTS:
            tokens = model.to_tokens(text, prepend_bos=True)
            _, cache = model.run_with_cache(tokens, names_filter=hook_name)

            x = cache[hook_name][0, 1:]  # skip the first token; shape [tokens, 768]
            acts = sae.encode(x)         # shape [tokens, 24576]
            originals.append(x)
            features.append(acts)
            rebuilts.append(sae.decode(acts))  # shape [tokens, 768]

    x = torch.cat(originals)
    x_hat = torch.cat(rebuilts)
    acts = torch.cat(features)

    l0 = (acts > 0).float().sum(dim=1).mean()

    error = ((x - x_hat) ** 2).sum()
    spread = ((x - x.mean(dim=0)) ** 2).sum()
    explained_variance = 1 - error / spread

    print("Tokens tested:      ", len(x))
    print("L0:                 ", round(l0.item(), 1))
    print("Explained variance: ", round(explained_variance.item(), 3))
