from __future__ import annotations

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from packaging.version import Version
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer
from sentence_transformers.cross_encoder.losses import CachedMultipleNegativesRankingLoss, MultipleNegativesRankingLoss


def _run_cross_encoder_ddp(rank: int, world_size: int, init_method: str, model_path: str, ddp_kwargs: dict) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, init_method=init_method, timeout=timedelta(seconds=60)
    )
    try:
        for loss_class, loss_kwargs in (
            (MultipleNegativesRankingLoss, {}),
            (CachedMultipleNegativesRankingLoss, {"mini_batch_size": 3}),
        ):
            model = CrossEncoder(model_path, device="cpu", local_files_only=True)
            model[0].unused = nn.Parameter(torch.ones(2))
            for module in model.modules():
                if isinstance(module, nn.Dropout):
                    module.p = 0.0
            model.train()
            reference = deepcopy(model)

            # Older torch versions can't broadcast buffers between multiple forward passes
            ddp = DistributedDataParallel(model, broadcast_buffers=False, **ddp_kwargs)
            if (
                loss_class is CachedMultipleNegativesRankingLoss
                and ddp.find_unused_parameters
                and Version(torch.__version__) < Version("2.4")
            ):
                continue  # not supported by the cached losses
            trainer = CrossEncoderTrainer.__new__(CrossEncoderTrainer)
            loss_fn = trainer.override_model_in_loss(loss_class(model, **loss_kwargs), ddp)
            reference_loss_fn = loss_class(reference, **loss_kwargs)

            queries = [f"query {rank} {idx}" for idx in range(4)]
            answers = [f"answer {rank} {idx}" + " more" * (idx + rank) for idx in range(4)]
            for step in range(2):
                for candidate, candidate_loss_fn in ((ddp, loss_fn), (reference, reference_loss_fn)):
                    candidate.zero_grad()
                    torch.manual_seed(step)  # same random negatives for both
                    candidate_loss_fn([queries, answers], None).backward()

                for (name, actual), expected in zip(model.named_parameters(), reference.parameters()):
                    if name.endswith("unused"):
                        assert actual.grad is None or not actual.grad.any()
                        continue
                    dist.all_reduce(expected.grad)
                    expected.grad.div_(world_size)
                    torch.testing.assert_close(
                        actual.grad,
                        expected.grad,
                        atol=1e-6,
                        rtol=1e-5,
                        msg=lambda msg: f"{loss_class.__name__}, {name}: {msg}",
                    )
    finally:
        dist.destroy_process_group()


def test_cross_encoder_forward_returns_dict(reranker_bert_tiny_model_v54: CrossEncoder) -> None:
    model = reranker_bert_tiny_model_v54
    features = model.preprocess([["query", "answer"]]).to(model.device)
    assert type(model(features)) is dict


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize("ddp_kwargs", [{"find_unused_parameters": True}, {"static_graph": True}])
def test_cross_encoder_ddp_gradients(
    tmp_path: Path, reranker_bert_tiny_model_v54: CrossEncoder, ddp_kwargs: dict
) -> None:
    model_path = str(tmp_path / "model")
    reranker_bert_tiny_model_v54.save_pretrained(model_path)
    init_method = (tmp_path / "store").as_uri()
    mp.spawn(_run_cross_encoder_ddp, args=(2, init_method, model_path, ddp_kwargs), nprocs=2, join=True)
