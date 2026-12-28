"""Step 1: load GPT-2 small and one pretrained SAE, then print their sizes."""

from sae_lens import SAE, SAETransformerBridge

RELEASE = "gpt2-small-res-jb" 
DEVICE = "cpu"


def load_sae(layer):
    return SAE.from_pretrained(
        release=RELEASE,
        sae_id=f"blocks.{layer}.hook_resid_pre",
        device=DEVICE,
    )


def load_model(sae):
    model_kwargs = sae.cfg.metadata.model_from_pretrained_kwargs or {}
    return SAETransformerBridge.boot_transformers("gpt2", device=DEVICE, **model_kwargs)


if __name__ == "__main__":
    sae = load_sae(layer=6)
    model = load_model(sae)

    print("GPT-2 layers:            ", model.cfg.n_layers)
    print("GPT-2 dimensions:        ", model.cfg.d_model)
    print("SAE input dimensions:    ", sae.cfg.d_in)
    print("SAE features:            ", sae.cfg.d_sae)
    print("SAE reads from:          ", sae.cfg.metadata.hook_name)
    print("Model settings for SAE:  ", sae.cfg.metadata.model_from_pretrained_kwargs)
