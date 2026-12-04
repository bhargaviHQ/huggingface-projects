"""Fixtures for the model tests: the real Qwen3.5 tokenizer and a tiny randomly initialised Qwen3.5
text model, so the tests run on CPU in seconds without downloading model weights."""

import pytest


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    except Exception as e:  # offline
        pytest.skip(f"tokenizer not available: {e}")


@pytest.fixture
def tiny(tok):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.AutoConfig.for_model(
        "qwen3_5_text", vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, tie_word_embeddings=True,
        # large init: with the default 0.02 the frozen tied output layer caps logits below 1,
        # so a random tiny model could not fit anything and the test would prove nothing
        initializer_range=0.5,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    model.eval()
    return model
