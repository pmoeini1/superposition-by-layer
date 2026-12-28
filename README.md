# Superposition by layer in GPT-2 small

Neural networks can represent more features than they have dimensions by letting features share directions. This is called **superposition**. This project uses pretrained sparse autoencoders (SAEs) to estimate how much of it there is at each layer of GPT-2 small.

![Estimated superposition by layer](figures/superposition_by_layer.png)

## Results

According to these SAEs, estimated superposition rises through the early and middle layers, then levels off.

| Layer | Effective features | Score (÷ 768) | L0 | Explained variance |
|---|---|---|---|---|
| 0 | 1,785 | 2.3 | 12.4 | 0.978 |
| 3 | 6,704 | 8.7 | 25.9 | 0.921 |
| 6 | 16,173 | 21.1 | 50.5 | 0.876 |
| 9 | 19,049 | 24.8 | 71.7 | 0.845 |
| 11 | 18,680 | 24.3 | 60.0 | 0.815 |

- **Score:** effective features per model dimension. Above 1 suggests superposition.
- **L0:** average number of SAE features active on each token.
- **Explained variance:** how well the SAE rebuilds GPT-2's activations (1 is perfect).

## Method

1. Take 101,600 tokens from OpenWebText: 800 chunks, each from a different document.
2. Run them through GPT-2 small and record the residual stream just before each of its 12 blocks. Layer 0 is therefore only the token and position embeddings.
3. Pass each layer's activations through its SAE from Joseph Bloom's [`gpt2-small-res-jb`](https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD/open-source-sparse-autoencoders-for-all-residual-stream) release (24,576 features each).
4. Find each feature's share `p` of the layer's total activation, then compute:

```
effective features = exp(-Σ p · log p)
score = effective features / 768
```

If N features are used equally, this gives N. Rarely used features add little. The measure comes from [Superposition as Lossy Compression](https://arxiv.org/abs/2512.13568).

## Limitations

- **This is an estimate that depends on the SAEs, not a true feature count.** L0 and explained variance also change across layers, so SAE differences may explain part of the pattern.
- **The score can't exceed 32** (24,576 / 768), so the leveling off may partly reflect SAE size.
- **Later layers are less certain**, because their SAEs reconstruct activations less accurately.
- **It only covers web text**, not code or other domains, and it doesn't measure the last block's output.
