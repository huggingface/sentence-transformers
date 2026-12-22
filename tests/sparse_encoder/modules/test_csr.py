from __future__ import annotations

import pickle
from contextlib import nullcontext
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.losses.csr import CSRReconstructionLoss, normalized_mean_squared_error
from sentence_transformers.sparse_encoder.modules import SparseAutoEncoder


# Create a wrapper to measure outputs of the forward method
class ForwardMethodWrapper:
    def __init__(self, model, is_inference: bool = True):
        self.model = model
        self.original_forward = model.forward
        self.is_inference = is_inference
        self.outputs = []

    def __call__(self, *args, **kwargs):
        # Set the model to training mode if is_train is True
        with torch.inference_mode() if self.is_inference else nullcontext():
            output = self.original_forward(*args, **kwargs)
        self.outputs.append(output)
        return output

    def reset(self):
        self.outputs = []


@pytest.mark.parametrize(
    ["is_inference", "expected_keys"],
    [
        (
            False,
            {
                "input_ids",
                "attention_mask",
                "token_type_ids",
                "token_embeddings",
                "sentence_embedding",
                "sentence_embedding_backbone",
                "sentence_embedding_encoded",
                "sentence_embedding_encoded_4k",
                "auxiliary_embedding",
                "decoded_embedding_k",
                "decoded_embedding_4k",
                "decoded_embedding_aux",
                "decoded_embedding_k_pre_bias",
                "modality",
            },
        ),
        (
            True,
            {"input_ids", "attention_mask", "token_type_ids", "token_embeddings", "sentence_embedding", "modality"},
        ),
    ],
)
def test_csr_outputs(csr_bert_tiny_model: SparseEncoder, is_inference: bool, expected_keys: set) -> None:
    model = csr_bert_tiny_model

    # Create the wrapper and replace the forward method
    wrapper = ForwardMethodWrapper(model, is_inference=is_inference)
    model.forward = wrapper

    # Run the encode method which should call forward internally
    inputs = model.preprocess(["This is a test sentence."])
    inputs = {
        key: value.to(model.device) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()
    }
    model(inputs)

    # Check that the model was called in the correct mode, and that the outputs contain the expected keys
    assert set(wrapper.outputs[0].keys()) == expected_keys
    # We don't have to restore the original forward method, as the model will not be reused


@pytest.mark.parametrize("mode", ["inference_mode", "eval", "no_grad"])
def test_csr_inference_does_not_update_dead_feature_stats(mode: str) -> None:
    module = SparseAutoEncoder(input_dim=4, hidden_dim=8, k=2, k_aux=2)
    features = {"sentence_embedding": torch.randn(2, 4)}

    if mode == "inference_mode":
        # forward() writes an inference tensor back into the dict, so the input must not be reused
        with torch.inference_mode():
            module({key: value.clone() for key, value in features.items()})
    elif mode == "eval":
        module.eval()
        module(dict(features))
    else:
        with torch.no_grad():
            module(dict(features))

    assert torch.equal(module.stats_last_nonzero, torch.zeros_like(module.stats_last_nonzero))


def test_csr_training_computes_auxiliary_latents_before_4k_update() -> None:
    module = SparseAutoEncoder(input_dim=5, hidden_dim=5, k=1, k_aux=1, dead_threshold=1)
    torch.nn.init.eye_(module.encoder.weight)
    module.stats_last_nonzero.fill_(1)

    with patch.object(module, "auxk_mask_fn", wraps=module.auxk_mask_fn) as auxk_mask:
        features = module({"sentence_embedding": torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])})

    auxk_mask.assert_called_once()
    torch.testing.assert_close(features["auxiliary_embedding"], torch.tensor([[0.0, 4.0, 0.0, 0.0, 0.0]]))
    torch.testing.assert_close(module.stats_last_nonzero, torch.tensor([1, 1, 1, 1, 3]))


def test_csr_training_without_auxiliary_latents() -> None:
    module = SparseAutoEncoder(input_dim=4, hidden_dim=8, k=2, k_aux=0)
    module.train()

    features = module({"sentence_embedding": torch.randn(2, 4)})

    assert features["auxiliary_embedding"] is None
    assert features["decoded_embedding_aux"] is None

    losses = CSRReconstructionLoss(model=None).compute_loss_from_embeddings([features])

    assert torch.isfinite(losses["reconstruction_loss_k"])
    assert torch.isfinite(losses["reconstruction_loss_4k"])
    assert losses["reconstruction_loss_aux"].item() == 0.0

    torch.stack(list(losses.values())).sum().backward()

    for parameter in module.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("k_aux", [0, 4])
def test_csr_normalized_perfect_reconstruction_has_zero_loss(k_aux: int) -> None:
    module = SparseAutoEncoder(input_dim=4, hidden_dim=16, k=4, k_aux=k_aux, normalize=True)
    module.train()
    with torch.no_grad():
        module.encoder.weight.zero_()
        module.encoder.weight[:4] = torch.eye(4)
        module.encoder.weight[4:8] = -torch.eye(4)

    torch.manual_seed(0)
    embeddings = torch.randn(8, 4) * 0.3 + 1.0
    features = module({"sentence_embedding": embeddings.clone()})

    torch.testing.assert_close(features["decoded_embedding_k"], embeddings, atol=1e-4, rtol=0)

    losses = CSRReconstructionLoss(model=None).compute_loss_from_embeddings([features])
    assert losses["reconstruction_loss_k"].item() < 1e-8
    if k_aux:
        torch.testing.assert_close(features["decoded_embedding_aux"], torch.zeros_like(embeddings))
        residual = embeddings - features["decoded_embedding_k"].detach()
        expected_aux_loss = normalized_mean_squared_error(torch.zeros_like(residual), residual)
        torch.testing.assert_close(losses["reconstruction_loss_aux"], expected_aux_loss)


@pytest.mark.parametrize("normalize", [False, True])
def test_csr_auxiliary_reconstruction_bias(normalize: bool) -> None:
    module = SparseAutoEncoder(input_dim=4, hidden_dim=16, k=4, k_aux=4, normalize=normalize)
    with torch.no_grad():
        module.encoder.weight.zero_()
        module.pre_bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))

    embeddings = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]], requires_grad=True)
    features = module({"sentence_embedding": embeddings})
    if normalize:
        expected_aux = module.pre_bias * embeddings.std(dim=-1, keepdim=True)
        expected_residual = embeddings - embeddings.mean(dim=-1, keepdim=True).detach()
    else:
        expected_aux = module.pre_bias.expand_as(embeddings)
        expected_residual = embeddings

    torch.testing.assert_close(features["decoded_embedding_aux"], expected_aux)
    losses = CSRReconstructionLoss(model=None).compute_loss_from_embeddings([features])
    expected_loss = normalized_mean_squared_error(expected_aux, expected_residual)
    torch.testing.assert_close(losses["reconstruction_loss_aux"], expected_loss)

    gradients = torch.autograd.grad(
        losses["reconstruction_loss_aux"], (module.pre_bias, embeddings), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(expected_loss, (module.pre_bias, embeddings))
    for gradient, expected_gradient in zip(gradients, expected_gradients):
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient, expected_gradient)


def test_csr_encode_does_not_update_dead_feature_stats(csr_bert_tiny_model: SparseEncoder) -> None:
    sparse_auto_encoder = csr_bert_tiny_model[-1]
    sparse_auto_encoder.stats_last_nonzero.zero_()

    csr_bert_tiny_model.encode(["This is a test sentence."] * 4, batch_size=1)

    assert torch.equal(
        sparse_auto_encoder.stats_last_nonzero, torch.zeros_like(sparse_auto_encoder.stats_last_nonzero)
    )


def test_csr_4k_latents_contain_the_k_latents() -> None:
    # Masking the dead latents for the auxiliary loss must not leak into the 4k latents
    torch.manual_seed(0)
    module = SparseAutoEncoder(input_dim=16, hidden_dim=64, k=4, k_aux=32)
    module.train()

    features = module({"sentence_embedding": torch.randn(8, 16)})

    latents_k = features["sentence_embedding"]
    latents_4k = features["sentence_embedding_encoded_4k"]
    kept = latents_k != 0
    assert kept.any()
    assert torch.equal(latents_4k[kept], latents_k[kept])
    assert torch.equal(
        features["sentence_embedding_encoded"], module.encode_pre_act(features["sentence_embedding_backbone"])
    )


def test_csr_caps_top_k_at_hidden_dim() -> None:
    module = SparseAutoEncoder(input_dim=3, hidden_dim=3, k=1, k_aux=4, dead_threshold=1)
    torch.nn.init.eye_(module.encoder.weight)
    module.stats_last_nonzero.fill_(1)
    embeddings = torch.tensor([[3.0, 2.0, 1.0]])

    features = module({"sentence_embedding": embeddings})
    torch.testing.assert_close(features["sentence_embedding"], torch.tensor([[3.0, 0.0, 0.0]]))
    torch.testing.assert_close(features["sentence_embedding_encoded_4k"], embeddings)
    torch.testing.assert_close(features["auxiliary_embedding"], torch.tensor([[0.0, 2.0, 1.0]]))

    with torch.inference_mode():
        features = module({"sentence_embedding": embeddings}, max_active_dims=4)
    torch.testing.assert_close(features["sentence_embedding"], embeddings)


def test_csr_pickle_roundtrip() -> None:
    module = SparseAutoEncoder(input_dim=4, hidden_dim=8, k=2, k_aux=4, dead_threshold=1)
    module.stats_last_nonzero.copy_(torch.arange(8))

    restored = pickle.loads(pickle.dumps(module))

    for name, tensor in module.state_dict().items():
        assert torch.equal(restored.state_dict()[name], tensor)
    embeddings = torch.randn(2, 4)
    with torch.inference_mode():
        expected = module({"sentence_embedding": embeddings})["sentence_embedding"]
        assert torch.equal(restored({"sentence_embedding": embeddings})["sentence_embedding"], expected)
    latents = torch.ones(2, 8)
    assert torch.equal(restored.auxk_mask_fn(latents), latents * (torch.arange(8) > 1))


def test_csr_copy_masks_with_its_own_dead_feature_stats() -> None:
    module = SparseAutoEncoder(input_dim=4, hidden_dim=8, k=2, k_aux=4, dead_threshold=1)
    copied = deepcopy(module)
    copied.stats_last_nonzero.fill_(2)

    latents = torch.ones(2, 8)
    assert torch.equal(copied.auxk_mask_fn(latents), latents)
    assert torch.equal(module.auxk_mask_fn(latents), torch.zeros_like(latents))


def test_csr_auxk_mask_uses_the_current_dead_threshold() -> None:
    module = SparseAutoEncoder(input_dim=4, hidden_dim=8, k=2, k_aux=4, dead_threshold=1)
    module.stats_last_nonzero.fill_(2)

    latents = torch.ones(2, 8)
    assert torch.equal(module.auxk_mask_fn(latents), latents)
    module.dead_threshold = 2
    assert torch.equal(module.auxk_mask_fn(latents), torch.zeros_like(latents))
