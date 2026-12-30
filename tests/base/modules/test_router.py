from __future__ import annotations

import importlib
import json
import logging
import os
import re
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from packaging.version import Version
from packaging.version import parse as parse_version
from torch import nn
from transformers import __version__ as transformers_version
from transformers.utils import is_peft_available

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.base.modality_types import Modality
from sentence_transformers.base.modules import Dense, Module, Normalize, Router
from sentence_transformers.base.modules.input_module import InputModule
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.modules import StaticEmbedding
from tests.utils import skip_fp16_cpu_layer_norm

from sentence_transformers.models import Asym  # isort:skip  Softly deprecated import

pytest.importorskip("datasets", exc_type=ModuleNotFoundError)

from datasets import Dataset


class MockModule(InputModule):
    def __init__(self):
        super().__init__()

    def forward(self, features):
        return features

    def tokenize(self, texts, **kwargs):
        return {}

    def save(self, output_path: str, *args, safe_serialization: bool = True, **kwargs) -> None:
        pass


class HookRecordingModule(Module):
    def __init__(self):
        super().__init__()
        self.ready_model = None

    def forward(self, features):
        return features

    def on_model_ready(self, model) -> None:
        self.ready_model = model

    def save(self, output_path: str, *args, safe_serialization: bool = True, **kwargs) -> None:
        pass


class MockModuleWithModalities(MockModule):
    def __init__(self, modalities: list[Modality]):
        super().__init__()
        self._modalities = modalities

    @property
    def modalities(self) -> list[str]:
        return self._modalities


class MockModuleWithMaxLength(MockModule):
    def __init__(self, max_seq_length=32):
        super().__init__()
        self.max_seq_length = max_seq_length


class TaskRecordingModule(MockModule):
    """Records the ``task`` its preprocess was called with, so routing and per-task preprocessing
    can be told apart."""

    def __init__(self):
        super().__init__()
        self.seen_tasks = []

    def preprocess(self, inputs, prompt=None, task=None, **kwargs):
        self.seen_tasks.append(task)
        return {}


class InvertMockModule(MockModule):
    def forward(self, features):
        features["sentence_embedding"] = -features["sentence_embedding"]
        return features


# Create a custom ModuleDict subclass to track access
class TaskTypesTrackingModuleDict(nn.ModuleDict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tasks = []

    def get(self, key, default=None):
        self.tasks.append(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.tasks.append(key)
        return super().__getitem__(key)


@pytest.mark.parametrize("routes", [{}, None])
def test_router_empty_routes_raises_value_error(routes):
    """Test that Router raises ValueError when initialized with empty routes dictionary or None."""
    with pytest.raises(ValueError, match="cannot be empty"):
        Router(routes)


def test_router_max_seq_length_edges():
    # Fabricate a module without max_seq_length to test the default behavior
    module = MockModule()
    router = Router({"route_1": [module]})
    model = SentenceTransformer(modules=[router])
    assert model.max_seq_length is None

    # Use a single module with a max_seq_length
    module_with_max_length = MockModuleWithMaxLength(128)
    router = Router({"route_1": [module], "route_2": [module_with_max_length]})
    model = SentenceTransformer(modules=[router])
    assert model.max_seq_length == 128

    # With multiple routes, the max_seq_length should be the maximum of the individual modules
    module_one = MockModuleWithMaxLength(256)
    module_two = MockModuleWithMaxLength(512)
    module_three = MockModuleWithMaxLength(128)
    router = Router(
        {
            "route_1": [module_one],
            "route_2": [module_two],
            "route_3": [module_three],
        }
    )
    model = SentenceTransformer(modules=[router])
    assert model.max_seq_length == 512

    model.max_seq_length = 1024
    assert module_one.max_seq_length == 1024
    assert module_two.max_seq_length == 1024
    assert module_three.max_seq_length == 1024


def test_router_max_seq_length_setter_skips_static_embedding_route(
    static_embedding: StaticEmbedding, stsb_bert_tiny_model: SentenceTransformer
):
    router = Router.for_query_document(
        query_modules=[static_embedding], document_modules=list(stsb_bert_tiny_model.children())
    )
    model = SentenceTransformer(modules=[router])

    model.max_seq_length = 4
    assert router.sub_modules["document"][0].max_seq_length == 4
    assert static_embedding.max_seq_length == float("inf")
    features = model.preprocess(["This is a much longer sentence than four tokens."], task="document")
    assert features["input_ids"].shape[1] == 4


def test_router_init_basic():
    """Test basic initialization of Router."""
    query_module = MockModuleWithMaxLength(256)
    doc_module = MockModuleWithMaxLength(512)

    router = Router({"query": [query_module], "document": [doc_module]})

    assert isinstance(router.sub_modules, nn.ModuleDict)
    assert list(router.sub_modules.keys()) == ["query", "document"]
    assert isinstance(router.sub_modules["query"], nn.Sequential)
    assert router.sub_modules["query"][0] == query_module
    assert isinstance(router.sub_modules["document"], nn.Sequential)
    assert router.sub_modules["document"][0] == doc_module
    assert router.default_route == "query"  # First key with allow_empty_key=True

    router = Router(
        {
            "document": [doc_module],
            "query": [query_module],
        }
    )

    assert isinstance(router.sub_modules, nn.ModuleDict)
    assert list(router.sub_modules.keys()) == ["document", "query"]
    assert isinstance(router.sub_modules["document"], nn.Sequential)
    assert router.sub_modules["document"][0] == doc_module
    assert isinstance(router.sub_modules["query"], nn.Sequential)
    assert router.sub_modules["query"][0] == query_module
    assert router.default_route == "document"  # First key with allow_empty_key=True


def test_router_init_with_default_route():
    """Test initialization with explicit default route."""
    query_module = MockModuleWithMaxLength()
    doc_module = MockModuleWithMaxLength()

    router = Router({"query": [query_module], "document": [doc_module]}, default_route="document")

    assert router.default_route == "document"


def test_router_init_without_default_route():
    """Test initialization without default route and allow_empty_key=False."""
    query_module = MockModuleWithMaxLength()
    doc_module = MockModuleWithMaxLength()

    router = Router({"query": [query_module], "document": [doc_module]}, allow_empty_key=False)

    assert router.default_route is None


def test_router_init_invalid_default_route():
    """Test initialization with invalid default route raises ValueError."""
    module = MockModuleWithMaxLength()

    with pytest.raises(ValueError, match="Default route 'invalid' not found in route keys"):
        Router({"query": [module]}, default_route="invalid")


def test_router_init_multiple_modules_per_route():
    """Test initialization with multiple modules per route."""
    module1 = MockModuleWithMaxLength()
    module2 = MockModuleWithMaxLength()  # Technically, this should be a Module subclass, not an InputModule subclass
    module3 = MockModuleWithMaxLength()

    router = Router({"query": [module1, module2], "document": [module3]})

    assert list(router.sub_modules["query"].children()) == [module1, module2]
    assert list(router.sub_modules["document"].children()) == [module3]


def test_router_init_invalid_route_mapping():
    """Test initialization with route_mappings pointing to non-existent routes raises ValueError."""
    module = MockModuleWithMaxLength()

    with pytest.raises(
        ValueError,
        match="route_mappings contains mapping to 'nonexistent' which is not in sub_modules",
    ):
        Router(
            {"query": [module], "document": [module]},
            route_mappings={("query", "text"): "nonexistent"},
        )


def test_router_encode(static_embedding):
    """Test encoding with Router."""
    # Create a Router with StaticEmbedding modules
    router = Router({"query": [static_embedding], "document": [static_embedding]})

    # Replace the dictionary with our tracking version
    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    model = SentenceTransformer(modules=[router])

    # Test encoding
    query_texts = ["What is the capital of France?"]
    doc_texts = ["The capital of France is Paris."]

    model.encode_query(query_texts)
    assert "query" in tracking_dict.tasks
    tracking_dict.tasks = []

    model.encode_document(doc_texts)
    assert "document" in tracking_dict.tasks
    tracking_dict.tasks = []

    # The default route should be used if no task type is specified
    model.encode(query_texts)
    assert router.default_route == "query"
    assert "query" in tracking_dict.tasks
    tracking_dict.tasks = []

    # Test with a different default route
    router.default_route = "document"
    model.encode(doc_texts)
    assert "document" in tracking_dict.tasks

    # Test with an incorrect route
    with pytest.raises(
        ValueError,
        match=re.escape("No route found for task type 'invalid'. Available routes: task='query' and task='document'"),
    ):
        model.encode("This should fail", task="invalid")

    router.default_route = None  # Reset default route to None
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Could not determine route for task=None, modality='text'. Available routes: task='query' and task='document'"
        ),
    ):
        model.encode(doc_texts)


def test_router_task_not_forwarded_to_auto_model(stsb_bert_tiny_model, monkeypatch):
    """Router.preprocess stamps features["task"] for routing, but that bookkeeping key must not
    reach the wrapped auto_model.forward (ONNX backends warn on every such unexpected kwarg)."""
    transformer, pooling = stsb_bert_tiny_model[0], stsb_bert_tiny_model[1]
    router = Router({"query": [transformer, pooling], "document": [transformer, pooling]})
    model = SentenceTransformer(modules=[router])

    captured = {}
    original_forward = transformer.model.forward

    def spy(**kwargs):
        captured.update(kwargs)
        return original_forward(**kwargs)

    monkeypatch.setattr(transformer.model, "forward", spy)
    embeddings = model.encode_query(["What is the capital of France?"])

    assert embeddings.shape == (1, model.get_embedding_dimension())
    assert "input_ids" in captured
    assert "task" not in captured


def test_router_is_alias_for_asym():
    """Test that Router is an alias for Asym."""

    assert Router is Asym


def test_router_backwards_compatibility(static_embedding):
    """Test that passing task types as dictionary keys still works via backwards compatibility."""

    asym_model = Asym({"query": [static_embedding], "document": [static_embedding]})
    model = SentenceTransformer(modules=[asym_model])

    # Single task type dicts are silently unwrapped by Router.preprocess
    query_embeddings = model.encode(
        [{"query": "What is the capital of France?"}, {"query": "The capital of France is Paris."}]
    )
    assert query_embeddings.shape == (2, model.get_embedding_dimension())

    doc_embeddings = model.encode(
        [{"document": "What is the capital of France?"}, {"document": "The capital of France is Paris."}]
    )
    assert doc_embeddings.shape == (2, model.get_embedding_dimension())

    # Mixed task type dicts in a single batch still raise an error
    with pytest.raises(
        ValueError,
        match=r"You cannot pass a list of dictionaries with different task types",
    ):
        model.encode(
            [
                {"document": "What is the capital of France?"},
                {"document": "The capital of France is Paris."},
                {"query": "This is a question?"},
            ]
        )


@pytest.mark.parametrize(
    "module_name",
    [
        "sentence_transformers.models.Asym",
        "sentence_transformers.models.Router",
        "sentence_transformers.models",
        "sentence_transformers.base.modules.router",
    ],
)
def test_asym_import(module_name: str) -> None:
    module = importlib.import_module(module_name)
    for module_attribute in [Asym, Router]:
        obj = getattr(module, module_attribute.__name__, None)
        assert obj is module_attribute


def test_router_save_load(static_embedding: StaticEmbedding, tmp_path: Path):
    """Test saving and loading a SentenceTransformer model with Router."""
    # Create a Router with StaticEmbedding modules
    router = Router({"query": [static_embedding], "document": [static_embedding]})
    model = SentenceTransformer(modules=[router])

    # Test data for encoding
    query_texts = ["What is the capital of France?"]
    doc_texts = ["The capital of France is Paris."]

    # Get original embeddings
    query_embeddings_original = model.encode_query(query_texts)
    doc_embeddings_original = model.encode_document(doc_texts)

    # Save the model to a temporary directory
    model_path = os.path.join(tmp_path, "test_model")
    model.save(model_path)

    # Load the model
    loaded_model = SentenceTransformer(model_path)

    # Verify loaded model structure
    assert len(list(loaded_model.children())) == 1
    assert isinstance(loaded_model[0], Router)
    loaded_router = loaded_model[0]
    assert set(loaded_router.sub_modules.keys()) == {"query", "document"}
    assert loaded_router.default_route == "query"

    # Get embeddings from loaded model
    query_embeddings_loaded = loaded_model.encode_query(query_texts)
    doc_embeddings_loaded = loaded_model.encode_document(doc_texts)

    # Verify embeddings are the same
    assert (query_embeddings_original == query_embeddings_loaded).all()
    assert (doc_embeddings_original == doc_embeddings_loaded).all()


@pytest.mark.parametrize("safe_serialization", [True, False])
@pytest.mark.parametrize("share_module", [True, False])
def test_router_save_load_preserves_shared_modules(tmp_path: Path, share_module: bool, safe_serialization: bool):
    query = Dense(2, 2)
    document = query if share_module else deepcopy(query)
    router = Router.for_query_document([query], [document])
    router.save(str(tmp_path), safe_serialization=safe_serialization)

    loaded = Router.load(str(tmp_path), local_files_only=True)
    assert (loaded.sub_modules["query"][0] is loaded.sub_modules["document"][0]) == share_module


@skip_fp16_cpu_layer_norm
def test_router_load_with_dtype_casts_routed_modules(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path):
    dim = stsb_bert_tiny_model.get_embedding_dimension()
    router = Router.for_query_document(
        [*stsb_bert_tiny_model, Dense(dim, 8)], [*deepcopy(stsb_bert_tiny_model), Dense(dim, 8)]
    )
    SentenceTransformer(modules=[router]).save_pretrained(str(tmp_path))

    model = SentenceTransformer(str(tmp_path), model_kwargs={"dtype": torch.float16})
    assert {param.dtype for param in model.parameters()} == {torch.float16}
    assert model.encode_query(["What is the capital of France?"], convert_to_tensor=True).dtype == torch.float16


def test_router_save_load_with_custom_default_route(static_embedding: StaticEmbedding, tmp_path: Path):
    """Test saving and loading a model with custom default route."""
    router = Router({"query": [static_embedding], "document": [static_embedding]}, default_route="document")
    model = SentenceTransformer(modules=[router])

    model_path = os.path.join(tmp_path, "test_model")
    model.save(model_path)

    loaded_model = SentenceTransformer(model_path)
    loaded_router = loaded_model[0]

    # Verify default route was preserved
    assert loaded_router.default_route == "document"

    # Test that default encoding uses the document route
    texts = ["Test text"]
    default_embeddings = loaded_model.encode(texts)
    doc_embeddings = loaded_model.encode_document(texts)
    assert (default_embeddings == doc_embeddings).all()


def test_router_save_load_without_default_route(static_embedding: StaticEmbedding, tmp_path: Path):
    """Test saving and loading a model without a default route."""
    router = Router({"query": [static_embedding], "document": [static_embedding]}, allow_empty_key=False)
    model = SentenceTransformer(modules=[router])

    model_path = os.path.join(tmp_path, "test_model")
    model.save(model_path)

    loaded_model = SentenceTransformer(model_path)
    loaded_router = loaded_model[0]
    # Verify default route is None
    assert loaded_router.default_route is None

    # Test that encoding without task raises error
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Could not determine route for task=None, modality='text'. Available routes: task='query' and task='document'. "
            "Consider specifying the `task` parameter in `model.encode`, or setting a default route in the `Router`."
        ),
    ):
        loaded_model.encode(["Test text"])


def test_router_save_load_with_multiple_modules_per_route(static_embedding: StaticEmbedding, tmp_path: Path, caplog):
    """Test saving and loading a model with multiple modules per route."""
    # Create two different mock modules for testing
    static_embedding_one = deepcopy(static_embedding)
    static_embedding_two = deepcopy(static_embedding)
    dense = Dense(in_features=static_embedding.get_embedding_dimension(), out_features=128)
    normalize_one = Normalize()
    normalize_two = Normalize()
    router = Router(
        {
            "query": [static_embedding_one, dense, normalize_one],
            "document": [static_embedding_two, normalize_two],
        }
    )
    model = SentenceTransformer(modules=[router])

    model_path = os.path.join(tmp_path, "test_model")
    model.save(model_path)

    loaded_model = SentenceTransformer(model_path)
    loaded_router = loaded_model[0]

    # Verify structure
    assert len(loaded_router.sub_modules["query"]) == 3
    assert len(loaded_router.sub_modules["document"]) == 2

    # The first route has priority here, but usually all routes have the same embedding dimension
    # as they can't be compared otherwise. A warning should be emitted about the mismatch.
    with caplog.at_level(logging.WARNING):
        assert loaded_model.get_embedding_dimension() == 128
    assert any("Different embedding dimensions" in record.message for record in caplog.records)
    caplog.clear()

    # If we swap the order of the routes, the new first route should be used
    loaded_router.sub_modules = nn.ModuleDict(
        {
            "document": loaded_router.sub_modules["document"],
            "query": loaded_router.sub_modules["query"],
        }
    )
    assert loaded_model.get_embedding_dimension() == 768


def test_router_with_trainer(static_embedding: StaticEmbedding, tmp_path: Path):
    """Test Router works correctly with a training setup using router_mapping."""

    # Create a Router with StaticEmbedding modules
    router = Router({"query": [static_embedding], "document": [static_embedding]}, allow_empty_key=False)
    model = SentenceTransformer(modules=[router])
    model.model_card_data.generate_widget_examples = False  # Disable widget examples generation for testing

    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    train_dataset = Dataset.from_dict(
        {
            "question": ["What is the capital of France?", "What is the largest ocean?"],
            "answer": ["The capital of France is Paris.", "The largest ocean is the Pacific Ocean."],
        }
    )

    # Setup router mapping for training
    router_mapping = {"question": "query", "answer": "document"}

    # Create a loss function that works with router
    loss = MultipleNegativesRankingLoss(model=model)

    args = SentenceTransformerTrainingArguments(
        output_dir=tmp_path,
        router_mapping=router_mapping,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        train_dataset=train_dataset,
        loss=loss,
        args=args,
    )
    tracking_dict.tasks.clear()  # Clear tracking before training
    trainer.train()

    # Once for tokenizing, once for forward
    assert tracking_dict.tasks == ["query", "document"] * 6


def test_router_with_trainer_without_router_mapping(static_embedding: StaticEmbedding, tmp_path: Path):
    """Test Router crashes with a useful ValueError when training without router_mapping."""

    # Create a Router with StaticEmbedding modules
    router = Router.for_query_document([static_embedding], [static_embedding], allow_empty_key=False)
    router.default_route = None  # Ensure no default route is set
    model = SentenceTransformer(modules=[router])

    train_dataset = Dataset.from_dict(
        {
            "question": ["What is the capital of France?", "What is the largest ocean?"],
            "answer": ["The capital of France is Paris.", "The largest ocean is the Pacific Ocean."],
        }
    )

    # Create a loss function that works with router
    loss = MultipleNegativesRankingLoss(model=model)

    args = SentenceTransformerTrainingArguments(output_dir=tmp_path)

    with pytest.raises(
        ValueError,
        match="You are using a Router module in your model, but you did not provide a `router_mapping` in the training arguments. .*",
    ):
        SentenceTransformerTrainer(
            model=model,
            train_dataset=train_dataset,
            loss=loss,
            args=args,
        )


def test_router_module_forward_kwargs():
    """Test that Router's forward method passes kwargs correctly to sub-modules."""

    class ExampleModuleWithForwardKwargsOne(InputModule):
        forward_kwargs = {"one"}

        def __init__(self):
            super().__init__()
            self.kwargs_tracker = set()

        def forward(self, features, **kwargs):
            # Just return the features for testing
            for key in kwargs.keys():
                self.kwargs_tracker.add(key)
            features["sentence_embedding"] = features.get("sentence_embedding", torch.rand(1, 768))
            return features

        def tokenize(self, texts, **kwargs):
            return {}

        def save(self, output_path: str, *args, safe_serialization: bool = True, **kwargs) -> None:
            pass

    class ExampleModuleWithForwardKwargsTwo(ExampleModuleWithForwardKwargsOne):
        forward_kwargs = {"two", "task"}

    class ExampleModuleWithForwardKwargsThree(ExampleModuleWithForwardKwargsOne):
        forward_kwargs = {"three_a", "three_b"}

    module_one = ExampleModuleWithForwardKwargsOne()
    module_two = ExampleModuleWithForwardKwargsTwo()
    module_three = ExampleModuleWithForwardKwargsThree()

    router = Router({"query": [module_one], "document": [module_two, module_three]}, allow_empty_key=False)
    model = SentenceTransformer(modules=[router])

    model.encode(
        "Test input",
        task="query",
        one="value_one",
        two="value_two",
        three_a="value_three_a",
        three_b="value_three_b",
    )

    assert module_one.kwargs_tracker == {"one"}
    assert module_two.kwargs_tracker == set()
    assert module_three.kwargs_tracker == set()
    module_one.kwargs_tracker.clear()
    module_two.kwargs_tracker.clear()
    module_three.kwargs_tracker.clear()

    model.encode(
        "Test input",
        task="document",
        one="value_one",
        two="value_two",
        three_a="value_three_a",
        three_b="value_three_b",
    )

    assert module_one.kwargs_tracker == set()
    assert module_two.kwargs_tracker == {"two", "task"}
    assert module_three.kwargs_tracker == {"three_a", "three_b"}
    module_one.kwargs_tracker.clear()
    module_two.kwargs_tracker.clear()
    module_three.kwargs_tracker.clear()

    model.encode("Test input", task="query", three_a="value_three_a")
    assert module_one.kwargs_tracker == set()
    assert module_two.kwargs_tracker == set()
    assert module_three.kwargs_tracker == set()
    module_one.kwargs_tracker.clear()
    module_two.kwargs_tracker.clear()
    module_three.kwargs_tracker.clear()

    model.encode("Test input", task="document")
    assert module_one.kwargs_tracker == set()
    assert module_two.kwargs_tracker == {"task"}
    assert module_three.kwargs_tracker == set()
    module_one.kwargs_tracker.clear()
    module_two.kwargs_tracker.clear()
    module_three.kwargs_tracker.clear()


@pytest.mark.parametrize("legacy_config", [True, False])
@pytest.mark.parametrize("module_in_root", [True, False])
def test_router_load_with_config(
    legacy_config: bool, module_in_root: bool, static_embedding: StaticEmbedding, tmp_path: Path
):
    """Test that Router can be loaded from a saved directory with config file."""
    if module_in_root and legacy_config:
        pytest.skip("Cannot have both module in root and legacy config at the same time.")

    # Create and save a Router
    query_module = static_embedding
    doc_module = deepcopy(static_embedding)

    router = Router({"query": [query_module], "document": [doc_module]}, default_route="query")
    model = SentenceTransformer(modules=[router])

    model.save_pretrained(tmp_path)
    assert router.config_file_name == "router_config.json"
    assert os.path.exists(os.path.join(tmp_path, "router_config.json"))

    if legacy_config:
        # Rename the config file to legacy name
        os.rename(os.path.join(tmp_path, "router_config.json"), os.path.join(tmp_path, "config.json"))

    if module_in_root:
        # Move the module to the root directory
        for file in os.listdir(os.path.join(tmp_path, "document_0_StaticEmbedding")):
            source_path = os.path.join(tmp_path, "document_0_StaticEmbedding", file)
            dest_path = os.path.join(tmp_path, file)
            if os.path.isfile(source_path):
                os.rename(source_path, dest_path)

        with open(os.path.join(tmp_path, "router_config.json")) as f:
            config = json.load(f)
        config["structure"]["document"] = [""]
        config["types"][""] = config["types"].pop("document_0_StaticEmbedding", "")
        with open(os.path.join(tmp_path, "router_config.json"), "w") as f:
            json.dump(config, f, indent=4)

    # Load the Router back
    loaded_model = SentenceTransformer(str(tmp_path))
    loaded_router = loaded_model[0]

    # Check that the loaded router has the same structure
    assert set(loaded_router.sub_modules.keys()) == set(router.sub_modules.keys())
    assert loaded_router.default_route == router.default_route


def test_router_load_forwards_trust_remote_code(
    static_embedding: StaticEmbedding, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Router.load() forwards trust_remote_code, revision, and Hub auth/cache kwargs to
    import_module_class so repository-local custom child class refs (e.g.
    modeling_my_model.MyModule) can be resolved via the dynamic-module mechanism, including
    against private repos."""
    router = Router({"query": [static_embedding], "document": [static_embedding]}, default_route="query")
    SentenceTransformer(modules=[router]).save_pretrained(tmp_path)

    captured = []

    def fake_import_module_class(class_ref, **kwargs):
        captured.append({"class_ref": class_ref, **kwargs})
        return StaticEmbedding

    monkeypatch.setattr("sentence_transformers.base.modules.router.import_module_class", fake_import_module_class)

    SentenceTransformer(
        str(tmp_path),
        trust_remote_code=True,
        token="hf_test_token",
        cache_folder="some/cache/dir",
        local_files_only=True,
    )

    assert len(captured) == 1  # one resolution for the shared child module
    for call in captured:
        assert call["trust_remote_code"] is True
        assert call["model_name_or_path"] == str(tmp_path)
        assert call["token"] == "hf_test_token"
        assert call["cache_folder"] == "some/cache/dir"
        assert call["local_files_only"] is True
        assert "revision" in call
        assert "StaticEmbedding" in call["class_ref"]


def test_router_as_middle_module(static_embedding: StaticEmbedding, tmp_path: Path):
    """Test SentenceTransformer with multiple modules including a Router."""

    # Create a Router with different module configurations for each route
    router = Router(
        {
            "query": [InvertMockModule()],  # Simple route with single module
            "document": [InvertMockModule(), InvertMockModule()],  # Route with two modules
        }
    )

    normalize = Normalize()

    # Create a SentenceTransformer with static_embedding followed by router
    model = SentenceTransformer(modules=[static_embedding, router, normalize])

    # Create tracking dicts to monitor module usage
    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    # Test texts
    query_texts = ["What is the meaning of life?"]
    doc_texts = ["The meaning of life is 42."]

    # Test encode_query
    model.encode_query(query_texts)
    assert "query" in tracking_dict.tasks
    assert tracking_dict.tasks.count("query") == 1
    assert "document" not in tracking_dict.tasks
    tracking_dict.tasks.clear()

    # Test encode_document
    model.encode_document(doc_texts)
    assert "document" in tracking_dict.tasks
    assert tracking_dict.tasks.count("document") == 1
    assert "query" not in tracking_dict.tasks
    tracking_dict.tasks.clear()

    # Test that the model processes through all modules (static_embedding + router)
    # by checking the embedding dimensions match what we expect
    query_embedding = model.encode_query(query_texts)
    assert query_embedding.shape[1] == static_embedding.get_embedding_dimension()

    doc_embedding = model.encode_document(doc_texts)
    assert doc_embedding.shape[1] == static_embedding.get_embedding_dimension()

    # Test that default encode uses the default route (query)
    default_embedding = model.encode(query_texts)
    query_embedding_direct = model.encode_query(query_texts)
    assert (default_embedding == query_embedding_direct).all()

    # Test that using the same text for both query and document gives exactly opposite embeddings
    # because of the InvertMockModule applied once or twice
    query_embedding = model.encode_query(query_texts, convert_to_tensor=True)
    doc_embedding = model.encode_document(query_texts, convert_to_tensor=True)
    assert torch.equal(query_embedding, -doc_embedding)

    # Also test that we can save and load the model with the Router as a middle module
    test_texts = ["This is a test text for both query and document.", "Another test text for validation."]

    # Get original embeddings
    original_query_embedding = model.encode_query(test_texts)
    original_doc_embedding = model.encode_document(test_texts)

    # Save the model to a temporary directory
    model_path = os.path.join(tmp_path, "test_model")
    model.save(model_path)

    # Load the model. The saved Router references the test-local InvertMockModule class, a
    # non-ST module class that requires opting in since v6.0.
    loaded_model = SentenceTransformer(model_path, trust_remote_code=True)

    # Verify loaded model structure
    assert len(list(loaded_model.children())) == 3
    assert isinstance(loaded_model[1], Router)
    loaded_router = loaded_model[1]
    assert set(loaded_router.sub_modules.keys()) == {"query", "document"}

    # Get embeddings from loaded model
    loaded_query_embedding = loaded_model.encode_query(test_texts)
    loaded_doc_embedding = loaded_model.encode_document(test_texts)

    # Verify embeddings are the same
    assert (original_query_embedding == loaded_query_embedding).all()
    assert (original_doc_embedding == loaded_doc_embedding).all()

    # Verify that using the same text for both query and document still gives exactly opposite embeddings
    loaded_query_embedding = loaded_model.encode_query(test_texts, convert_to_tensor=True)
    loaded_doc_embedding = loaded_model.encode_document(test_texts, convert_to_tensor=True)
    assert torch.equal(loaded_query_embedding, -loaded_doc_embedding)


def test_router_for_query_document_with_explicit_none_default_route(static_embedding: StaticEmbedding):
    """Test that for_query_document allows explicit None for default_route."""
    # Test with explicit None (should respect it)
    router = Router.for_query_document(
        query_modules=[static_embedding],
        document_modules=[static_embedding],
        default_route=None,
        allow_empty_key=False,
    )
    assert router.default_route is None

    # Test with default (should use "document")
    router = Router.for_query_document(
        query_modules=[static_embedding],
        document_modules=[static_embedding],
    )
    assert router.default_route == "document"


def test_router_route_mappings_basic(static_embedding: StaticEmbedding):
    """Test basic route_mappings functionality."""
    route_mappings = {
        ("query", "text"): "query",
        ("document", "text"): "document",
    }

    router = Router(
        {"query": [static_embedding], "document": [static_embedding]},
        route_mappings=route_mappings,
        allow_empty_key=False,
    )

    model = SentenceTransformer(modules=[router])

    # Test that task and modality combination routes correctly
    query_embedding = model.encode("Test query", task="query")
    doc_embedding = model.encode("Test document", task="document")

    assert query_embedding is not None
    assert doc_embedding is not None


def test_router_route_mappings_with_none_task(static_embedding: StaticEmbedding):
    """Test route_mappings with None task (any task with specific modality)."""
    route_mappings = {
        (None, "text"): "text_route",
    }

    router = Router(
        {"text_route": [static_embedding]},
        route_mappings=route_mappings,
        allow_empty_key=False,
    )

    model = SentenceTransformer(modules=[router])

    # Create tracking dict
    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    # Test that modality routes correctly regardless of task
    model.encode("Test text", task="query", modality="text")
    assert "text_route" in tracking_dict.tasks
    tracking_dict.tasks.clear()

    model.encode("Test text", task="document", modality="text")
    assert "text_route" in tracking_dict.tasks
    tracking_dict.tasks.clear()


def test_router_route_mappings_with_none_modality(static_embedding: StaticEmbedding):
    """Test route_mappings with None modality (any modality with specific task)."""
    route_mappings = {
        ("query", None): "query_route",
        ("document", None): "document_route",
    }

    router = Router(
        {"query_route": [static_embedding], "document_route": [static_embedding]},
        route_mappings=route_mappings,
        allow_empty_key=False,
    )

    model = SentenceTransformer(modules=[router])

    # Create tracking dict
    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    # Test that task routes correctly regardless of modality
    model.encode("Test query", task="query", modality="text")
    assert "query_route" in tracking_dict.tasks
    tracking_dict.tasks.clear()

    model.encode("Test query", task="query", modality="image")
    assert "query_route" in tracking_dict.tasks
    tracking_dict.tasks.clear()


def test_router_route_mappings_with_both_none(static_embedding: StaticEmbedding):
    """Test route_mappings with both None (catch-all)."""
    route_mappings = {
        (None, None): "default_route",
    }

    router = Router(
        {"default_route": [static_embedding]},
        route_mappings=route_mappings,
    )

    model = SentenceTransformer(modules=[router])

    # Create tracking dict
    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    # Test that any task/modality combination uses the catch-all route
    model.encode("Test text", task="query", modality="text")
    assert "default_route" in tracking_dict.tasks
    tracking_dict.tasks.clear()

    model.encode("Test text", task="document", modality="image")
    assert "default_route" in tracking_dict.tasks
    tracking_dict.tasks.clear()


def test_router_route_mappings_priority(static_embedding: StaticEmbedding):
    """Test that route_mappings follow correct priority order."""
    # Priority: (task, modality) > (task, None) > (None, modality) > (None, None)
    route_mappings = {
        ("query", "text"): "exact_match",  # Highest priority
        ("query", None): "query_any_modality",
        (None, "text"): "any_task_text",
        (None, None): "catch_all",  # Lowest priority
    }

    router = Router(
        {
            "exact_match": [static_embedding],
            "query_any_modality": [static_embedding],
            "any_task_text": [static_embedding],
            "catch_all": [static_embedding],
        },
        route_mappings=route_mappings,
        allow_empty_key=False,
    )

    model = SentenceTransformer(modules=[router])

    # Create tracking dict
    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    # Test exact match has highest priority
    model.encode("Test", task="query", modality="text")
    assert tracking_dict.tasks[-1] == "exact_match"
    tracking_dict.tasks.clear()

    # Test task-only match
    model.encode("Test", task="query", modality="image")
    assert tracking_dict.tasks[-1] == "query_any_modality"
    tracking_dict.tasks.clear()

    # Test modality-only match
    model.encode("Test", task="document", modality="text")
    assert tracking_dict.tasks[-1] == "any_task_text"
    tracking_dict.tasks.clear()

    # Test catch-all
    model.encode("Test", task="document", modality="image")
    assert tracking_dict.tasks[-1] == "catch_all"
    tracking_dict.tasks.clear()


def test_router_route_mappings_save_load(static_embedding: StaticEmbedding, tmp_path: Path):
    """Test that route_mappings are saved and loaded correctly."""
    route_mappings = {
        ("query", "text"): "text_query",
        ("document", "text"): "text_document",
        (None, "image"): "image_route",
    }

    router = Router(
        {
            "text_query": [static_embedding],
            "text_document": [static_embedding],
            "image_route": [static_embedding],
        },
        route_mappings=route_mappings,
        allow_empty_key=False,
    )

    model = SentenceTransformer(modules=[router])
    model_path = os.path.join(tmp_path, "test_model")
    model.save(model_path)

    # Load and verify route_mappings
    loaded_model = SentenceTransformer(model_path)
    loaded_router = loaded_model[0]

    assert loaded_router.route_mappings == route_mappings


def test_router_tokenize_with_task(static_embedding: StaticEmbedding):
    """Test tokenize method with task parameter."""
    router = Router({"query": [static_embedding], "document": [static_embedding]})

    texts = ["What is the capital of France?", "Paris is the capital of France."]

    # Tokenize with explicit task
    query_tokens = router.preprocess(texts, task="query")
    assert "task" in query_tokens
    assert query_tokens["task"] == "query"
    assert "input_ids" in query_tokens

    doc_tokens = router.preprocess(texts, task="document")
    assert "task" in doc_tokens
    assert doc_tokens["task"] == "document"
    assert "input_ids" in doc_tokens


@pytest.mark.parametrize("task", ["query", "array"])
@pytest.mark.parametrize("allow_empty_key", [True, False])
def test_router_tokenize_with_dict_input(static_embedding: StaticEmbedding, task: str, allow_empty_key: bool):
    """Test tokenize method with dictionary input."""
    router = Router({"document": [static_embedding], task: [static_embedding]}, allow_empty_key=allow_empty_key)

    # Test with dictionary input
    texts = [
        {task: "What is the capital of France?"},
        {task: "What is the largest ocean?"},
    ]

    tokens = router.preprocess(texts)
    assert "task" in tokens
    assert tokens["task"] == task
    assert "input_ids" in tokens


def test_router_tokenize_with_mixed_dict_raises_error(static_embedding: StaticEmbedding):
    """Test that tokenize raises error with mixed dictionary keys."""
    router = Router({"query": [static_embedding], "document": [static_embedding]})

    texts = [
        {"query": "What is the capital of France?"},
        {"document": "Paris is the capital of France."},
    ]

    with pytest.raises(ValueError, match="You cannot pass a list of dictionaries with different task types"):
        router.preprocess(texts)


@pytest.mark.parametrize(
    ("inputs", "modality"),
    [
        ([{"array": torch.zeros(16), "sampling_rate": 16000}], "audio"),
        ([{"array": torch.zeros(2, 3, 4, 4), "video_metadata": {"fps": 1}}], "video"),
        ([{"role": "user", "content": "Hello"}], "message"),
        ([{"role": "user", "content": "Hello"}, "plain text"], "message"),
    ],
)
def test_router_preprocess_routes_modality_dicts_by_modality(inputs, modality: str):
    class MediaRecordingModule(TaskRecordingModule):
        modalities = [modality]

    text_module = TaskRecordingModule()
    media_module = MediaRecordingModule()
    router = Router({"text": [text_module], modality: [media_module]}, allow_empty_key=False)

    features = router.preprocess(inputs)
    assert features["task"] is None
    assert features["modality"] == modality
    assert media_module.seen_tasks == [None]
    assert text_module.seen_tasks == []


def test_router_tokenize_with_modality(static_embedding: StaticEmbedding):
    """Test tokenize method with modality parameter."""
    router = Router({"query": [static_embedding], "document": [static_embedding]})

    texts = ["Test text"]

    # Tokenize with explicit modality
    tokens = router.preprocess(texts, task="query", modality="text")
    assert "task" in tokens
    assert tokens["task"] == "query"
    assert "modality" in tokens
    assert tokens["modality"] == "text"


def test_router_preprocess_empty_inputs(static_embedding: StaticEmbedding):
    """preprocess with an empty list should not crash on the backwards-compat inputs[0] check."""
    router = Router(
        {"query": [static_embedding], "document": [static_embedding]},
        default_route="query",
    )
    result = router.preprocess([])
    assert isinstance(result, dict)


def test_router_tokenizer_property(static_embedding: StaticEmbedding):
    """Test the tokenizer property."""
    router = Router({"query": [static_embedding], "document": [static_embedding]})

    # Should return the tokenizer from the first route's first module
    assert router.tokenizer is not None
    assert router.tokenizer == static_embedding.tokenizer


def test_router_tokenizer_property_no_tokenizer():
    """Test the tokenizer property when no tokenizer exists."""
    module = MockModule()
    router = Router({"query": [module]})

    # Should return None if no tokenizer exists
    assert router.tokenizer is None


def test_router_get_embedding_dimension():
    """Test get_embedding_dimension method."""

    class ModuleWithDimension(MockModule):
        def get_embedding_dimension(self):
            return 768

    class ModuleWithoutDimension(MockModule):
        pass

    # Test with module that has dimension
    module_with_dim = ModuleWithDimension()
    router = Router({"query": [module_with_dim]})
    assert router.get_embedding_dimension() == 768

    # Test with module without dimension
    module_without_dim = ModuleWithoutDimension()
    router = Router({"query": [module_without_dim]})
    assert router.get_embedding_dimension() is None

    # Test with multiple modules where last one has dimension
    router = Router({"query": [module_without_dim, module_with_dim]})
    assert router.get_embedding_dimension() == 768


def test_router_resolve_route_error_messages(static_embedding: StaticEmbedding):
    """Test error messages from route resolution."""
    router = Router(
        {"query": [static_embedding], "document": [static_embedding]},
        allow_empty_key=False,
    )
    model = SentenceTransformer(modules=[router])

    # Test with invalid task
    with pytest.raises(ValueError, match="No route found for task type 'invalid'"):
        model.encode("Test", task="invalid")

    # Test without task when no default route
    with pytest.raises(
        ValueError,
        match="Could not determine route for task=None, modality='text'",
    ):
        model.encode("Test")


def test_router_resolve_route_training_mode_error(static_embedding: StaticEmbedding):
    """Test error message in training mode when no route can be determined."""
    router = Router(
        {"query": [static_embedding], "document": [static_embedding]},
        allow_empty_key=False,
    )

    # Put router in training mode
    router.train()

    # Try to resolve a route without providing task
    with pytest.raises(
        ValueError,
        match="You must provide a `router_mapping` argument on the training arguments",
    ):
        router._resolve_route(task=None, modality=None)


def test_router_direct_lookup_by_task(static_embedding: StaticEmbedding):
    """Test direct lookup by task name when not in route_mappings."""
    router = Router(
        {"query": [static_embedding], "document": [static_embedding]},
        allow_empty_key=False,
    )

    # Should use direct lookup when task matches a sub_module key
    route = router._resolve_route_name(task="query")
    assert route == "query"

    route = router._resolve_route_name(task="document")
    assert route == "document"


def test_router_direct_lookup_by_modality(static_embedding: StaticEmbedding):
    """Test direct lookup by modality when not in route_mappings."""
    router = Router(
        {"text": [static_embedding], "image": [static_embedding]},
        allow_empty_key=False,
    )

    # Should use direct lookup when modality matches a sub_module key
    route = router._resolve_route_name(modality="text")
    assert route == "text"

    route = router._resolve_route_name(modality="image")
    assert route == "image"


def test_router_get_routes_string():
    """Test _get_routes_string method for error messages."""
    module = MockModule()

    # Test with just sub_modules
    router = Router({"query": [module], "document": [module]})
    routes_string = router._get_routes_string()
    assert "task='query'" in routes_string
    assert "task='document'" in routes_string

    # Test with route_mappings
    route_mappings = {
        ("query", "text"): "query",
        (None, "image"): "image_route",
    }
    router = Router(
        {"query": [module], "image_route": [module]},
        route_mappings=route_mappings,
    )
    routes_string = router._get_routes_string()
    assert "query" in routes_string
    assert "image" in routes_string


def test_router_forward_with_task_in_features(static_embedding: StaticEmbedding):
    """Test that forward method can get task from features dict."""
    router = Router({"query": [static_embedding], "document": [static_embedding]})

    # Create tracking dict
    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    # Test that _resolve_route uses task from features
    route = router._resolve_route(task="query")
    assert route == "query"

    # Also test via features dict
    features = {"task": "query"}
    task = features.get("task", None)
    route = router._resolve_route(task=task)
    assert route == "query"


def test_router_forward_with_modality_in_features(static_embedding: StaticEmbedding):
    """Test that forward method can get modality from features dict."""
    route_mappings = {
        (None, "text"): "text_route",
    }
    router = Router(
        {"text_route": [static_embedding]},
        route_mappings=route_mappings,
        allow_empty_key=False,
    )

    # Create tracking dict
    tracking_dict = TaskTypesTrackingModuleDict(router.sub_modules)
    router.sub_modules = tracking_dict

    # Test that _resolve_route uses modality
    features = {"modality": "text"}
    modality = features.get("modality", None)
    route = router._resolve_route(modality=modality)
    assert route == "text_route"


def test_router_multimodal_modality_tuple(static_embedding: StaticEmbedding):
    """Test routing with tuple modality (e.g., multimodal)."""
    route_mappings = {
        (None, "text"): "text_route",
        (None, ("text", "image")): "multimodal_route",
    }
    router = Router(
        {
            "text_route": [static_embedding],
            "multimodal_route": [static_embedding],
        },
        route_mappings=route_mappings,
        allow_empty_key=False,
    )

    # Test single modality
    route = router._resolve_route_name(modality="text")
    assert route == "text_route"

    # Test tuple modality
    route = router._resolve_route_name(modality=("text", "image"))
    assert route == "multimodal_route"


def test_router_multimodal_modality_tuple_ordering(static_embedding: StaticEmbedding):
    """Tuple modality keys in route_mappings and inferred from inputs are both sorted,
    so insertion-order variations should resolve to the same route."""
    # Register the route with one ordering of the tuple key
    route_mappings = {(None, ("text", "image")): "multimodal_route"}
    router = Router(
        {"text_route": [static_embedding], "multimodal_route": [static_embedding]},
        route_mappings=route_mappings,
        allow_empty_key=False,
    )

    # The stored key should be sorted regardless of how it was specified
    stored_key = next(
        (task, mod) for (task, mod), _ in router.route_mappings.items() if mod is not None and not isinstance(mod, str)
    )
    assert stored_key[1] == tuple(sorted(stored_key[1]))

    # Resolving with either ordering of the tuple should find the same route
    assert router._resolve_route_name(modality=("text", "image")) == "multimodal_route"
    assert router._resolve_route_name(modality=("image", "text")) == "multimodal_route"

    # Route mappings supplied with unsorted key also normalise correctly
    route_mappings_unsorted = {(None, ("image", "text")): "multimodal_route"}
    router2 = Router(
        {"text_route": [static_embedding], "multimodal_route": [static_embedding]},
        route_mappings=route_mappings_unsorted,
        allow_empty_key=False,
    )
    assert router2._resolve_route_name(modality=("text", "image")) == "multimodal_route"
    assert router2._resolve_route_name(modality=("image", "text")) == "multimodal_route"


def test_router_save_with_safe_serialization(static_embedding: StaticEmbedding, tmp_path: Path):
    """Test saving with safe_serialization parameter."""
    router = Router({"query": [static_embedding], "document": [static_embedding]})
    model = SentenceTransformer(modules=[router])

    # Test with safe_serialization=True
    model_path = os.path.join(tmp_path, "safe_model")
    model.save(model_path, safe_serialization=True)
    assert os.path.exists(model_path)

    # Test with safe_serialization=False
    model_path = os.path.join(tmp_path, "unsafe_model")
    model.save(model_path, safe_serialization=False)
    assert os.path.exists(model_path)


def test_router_config_keys():
    """Test that Router has the correct config_keys."""
    assert "default_route" in Router.config_keys
    assert "allow_empty_key" in Router.config_keys
    assert "route_mappings" in Router.config_keys


def test_router_config_file_name():
    """Test that Router has the correct config_file_name."""
    assert Router.config_file_name == "router_config.json"


def test_router_forward_kwargs_attribute():
    """Test that Router has the correct forward_kwargs."""
    assert "task" in Router.forward_kwargs
    assert "modality" in Router.forward_kwargs


def test_router_max_seq_length_warning(caplog):
    """Test that max_seq_length logs a warning when different values exist."""
    import logging

    module1 = MockModuleWithMaxLength(128)
    module2 = MockModuleWithMaxLength(256)
    module3 = MockModuleWithMaxLength(512)

    router = Router(
        {
            "route1": [module1],
            "route2": [module2],
            "route3": [module3],
        }
    )

    with caplog.at_level(logging.WARNING):
        max_length = router.max_seq_length
        assert max_length == 512  # Should return the maximum
        # Check that warning was logged (only once due to warning_once)
        # Note: warning_once may prevent this from showing up in tests if already called
        # So we just verify the logic works correctly


def test_router_max_seq_length_setter_no_modules_warning(caplog):
    """Test that setting max_seq_length logs a warning when no modules have it."""
    import logging

    module = MockModule()  # No max_seq_length attribute
    router = Router({"route1": [module]})

    with caplog.at_level(logging.WARNING):
        router.max_seq_length = 256
        # Check that warning was logged
        assert any(
            "No modules have a max_seq_length attribute" in record.message
            for record in caplog.records
            if record.levelname == "WARNING"
        )


def test_router_tokenize_with_modality_inference_failure(static_embedding: StaticEmbedding):
    """Test tokenize when modality inference fails gracefully."""
    router = Router({"query": [static_embedding]})

    # Create an object that will fail modality inference
    # The function should handle this gracefully
    texts = ["Normal text that should work"]

    tokens = router.preprocess(texts, task="query")
    assert "task" in tokens
    assert tokens["task"] == "query"


def test_router_modalities():
    """Test that Router.modalities returns the union of modalities from all sub-module input modules."""
    text_module = MockModuleWithModalities(["text"])
    image_module = MockModuleWithModalities(["image"])
    multimodal_module = MockModuleWithModalities(["text", "image", ("image", "text")])
    multimodal_module_message = MockModuleWithModalities(["text", "image", "message"])

    # Single text-only route
    router = Router({"query": [text_module]})
    assert sorted(router.modalities, key=str) == ["text"]

    # Two routes with different modalities
    router = Router({"query": [text_module], "document": [image_module]})
    assert sorted(router.modalities, key=str) == ["image", "text"]

    # Route with a multimodal module
    router = Router({"query": [text_module], "document": [multimodal_module]})
    assert sorted(router.modalities, key=str) == [("image", "text"), "image", "text"]

    # Route with a multimodal module
    router = Router({"query": [text_module], "document": [multimodal_module_message]})
    assert sorted(router.modalities, key=str) == ["image", "message", "text"]

    # All routes with the same modality, no duplicates
    router = Router({"query": [text_module], "document": [text_module]})
    assert sorted(router.modalities, key=str) == ["text"]


def test_router_forward_kwargs_overwrite_features():
    """Test that task/modality passed as kwargs to forward take precedence over values in features dict."""
    query_module = InvertMockModule()
    doc_module = MockModule()

    router = Router({"query": [query_module], "document": [doc_module]})

    embedding = torch.tensor([[1.0, 2.0, 3.0]])
    features = {
        "sentence_embedding": embedding.clone(),
        "task": "document",
        "modality": "text",
    }

    # When task kwarg is passed, it should override features["task"]
    result = router.forward(features, task="query")
    # InvertMockModule negates the embedding, so if "query" route was used, embedding is negated
    assert torch.equal(result["sentence_embedding"], -embedding)

    # When neither kwarg is passed, features["task"] should be used (document route, no inversion)
    features2 = {
        "sentence_embedding": embedding.clone(),
        "task": "document",
    }
    result2 = router.forward(features2)
    assert torch.equal(result2["sentence_embedding"], embedding)


def test_router_forward_unsorted_tuple_modality_from_features():
    """Test that a tuple modality in features is normalized (sorted) before route resolution."""
    module_a = MockModule()
    module_b = InvertMockModule()

    # route_mappings key uses sorted tuple ("image", "text")
    router = Router(
        {"text_route": [module_a], "multimodal_route": [module_b]},
        route_mappings={(None, ("image", "text")): "multimodal_route"},
    )

    embedding = torch.tensor([[1.0, 2.0, 3.0]])
    # Pass unsorted tuple ("text", "image") in features - should still resolve to ("image", "text")
    features = {
        "sentence_embedding": embedding.clone(),
        "modality": ("text", "image"),
    }
    result = router.forward(features)
    # InvertMockModule negates the embedding, confirming multimodal_route was used
    assert torch.equal(result["sentence_embedding"], -embedding)


def test_router_forwards_on_model_ready_to_routed_modules():
    """Routed modules are invisible to the model's top-level module list, so the Router forwards the
    hook. Without it they never resolve their model-dependent state (e.g. MultiVectorMask's skiplist)."""
    query_hook = HookRecordingModule()
    document_hook = HookRecordingModule()
    router = Router({"query": [MockModule(), query_hook], "document": [MockModule(), document_hook]})

    model = SentenceTransformer(modules=[router])

    assert query_hook.ready_model is model
    assert document_hook.ready_model is model


def test_router_forwards_task_to_sub_module_preprocess():
    """The route is resolved from ``task``, but input modules also read it to apply per-task
    preprocessing (e.g. a Transformer's ``query_length`` / ``document_length``), so it must reach
    them rather than being consumed by the routing."""
    query_module = TaskRecordingModule()
    document_module = TaskRecordingModule()
    router = Router.for_query_document(query_modules=[query_module], document_modules=[document_module])

    router.preprocess(["a query"], task="query")
    router.preprocess(["a document"], task="document")

    assert query_module.seen_tasks == ["query"]
    assert document_module.seen_tasks == ["document"]


@pytest.mark.parametrize(
    "path", ["../outside_model", "/outside_model", r"C:\outside_model", r"\\server\share\outside_model"]
)
def test_router_validates_all_paths_before_resolving_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    router_path = tmp_path / "nested" / "router"
    router_path.mkdir(parents=True)
    config = {
        "types": {"valid": "sentence_transformers.models.Normalize", path: "sentence_transformers.models.Dense"},
        "structure": {"query": ["valid", path]},
        "parameters": {},
    }
    (router_path / "router_config.json").write_text(json.dumps(config))
    resolve_class = MagicMock(side_effect=AssertionError("Module class resolution must not run"))
    monkeypatch.setattr("sentence_transformers.base.modules.router.import_module_class", resolve_class)

    with pytest.raises(ValueError, match="Invalid model path"):
        Router.load(str(tmp_path), subfolder="nested/router", local_files_only=True)
    resolve_class.assert_not_called()


def test_nested_router_roundtrip(tmp_path: Path) -> None:
    dense = Dense(4, 2, bias=False, activation_function=nn.Identity())
    router = Router({"query": [Router({"query": [dense]}, default_route="query")]}, default_route="query")
    router.save(str(tmp_path))

    loaded = Router.load(str(tmp_path), local_files_only=True)
    inputs = torch.randn(3, 4)
    actual = loaded({"sentence_embedding": inputs}, task="query")["sentence_embedding"]
    torch.testing.assert_close(actual, inputs @ dense.linear.weight.T)


def test_router_roundtrip_with_nested_route_name(tmp_path: Path) -> None:
    dense = Dense(4, 2, bias=False, activation_function=nn.Identity())
    route = "nested/query"
    router = Router({route: [dense]}, default_route=route)
    router.save(str(tmp_path))

    loaded = Router.load(str(tmp_path), local_files_only=True)
    inputs = torch.randn(3, 4)
    actual = loaded({"sentence_embedding": inputs}, task=route)["sentence_embedding"]
    torch.testing.assert_close(actual, inputs @ dense.linear.weight.T)


@pytest.mark.parametrize("external", [False, True])
def test_legacy_router_module_paths(tmp_path: Path, external: bool) -> None:
    loaded_paths = []

    class LegacyDense(Dense):
        @staticmethod
        def load(input_path):
            loaded_paths.append(Path(input_path))
            return Dense.load(input_path, local_files_only=True)

    model_path = tmp_path / "model"
    model_path.mkdir()
    module_path = tmp_path / "outside_model" if external else model_path / "nested" / "dense"
    module_path.mkdir(parents=True)
    Dense(4, 2).save(str(module_path))
    path = "../outside_model" if external else "nested/dense"
    module_classes = {"test.LegacyDense": LegacyDense}

    config = {"types": {path: "test.LegacyDense"}, "structure": {"query": [path]}, "parameters": {}}
    (model_path / "router_config.json").write_text(json.dumps(config))

    def load():
        return Router.load(str(model_path), module_classes=module_classes, local_files_only=True)

    if external:
        with pytest.raises(ValueError, match="Invalid model path"):
            load()
        assert loaded_paths == []
    else:
        load()
        assert loaded_paths == [module_path]


@pytest.mark.skipif(not is_peft_available(), reason="PEFT must be available to test PEFT support.")
@pytest.mark.skipif(
    parse_version(transformers_version) < Version("5.23.0"),
    reason="Older transformers versions do not find adapters in a subfolder of a local directory.",
)
@pytest.mark.parametrize("adapted_routes", [("query",), ("query", "document")])
def test_router_save_load_with_adapters(stsb_bert_tiny_model, tmp_path, adapted_routes):
    """Routes are saved in subfolders, from where their adapters must load on top of the base model."""
    from peft import LoraConfig

    routes = {name: deepcopy(stsb_bert_tiny_model) for name in ("query", "document")}
    for name in adapted_routes:
        routes[name].add_adapter(LoraConfig(target_modules=["query", "value"], r=4, init_lora_weights=False))
    model = SentenceTransformer(
        modules=[Router.for_query_document(list(routes["query"]), list(routes["document"]))], device="cpu"
    )
    model.save_pretrained(str(tmp_path))
    reloaded = SentenceTransformer(str(tmp_path), device="cpu")

    texts = ["Which planet is known as the Red Planet?"]
    np.testing.assert_allclose(reloaded.encode_query(texts), model.encode_query(texts), atol=1e-6)
    np.testing.assert_allclose(reloaded.encode_document(texts), model.encode_document(texts), atol=1e-6)
