Kernel acceleration
===================

A kernel is an implementation of an operation tuned for a particular device.
For example, Qwen3 normalizes its hidden states several times in each transformer
block. Using a faster CUDA kernel for that normalization saves time at every
block, which can improve the throughput of the whole encoder.

.. _enabling-kernels:

Using kernels
-------------

With Transformers 5.25.0 or later, PyTorch models use compatible kernels from the
Hugging Face Hub by default. Transformers includes the ``kernels`` package, so the
:class:`~sentence_transformers.sentence_transformer.model.SentenceTransformer` below
can leave ``use_kernels`` at its default (``None``) when encoding passages with Qwen3 on CUDA.

.. code-block:: python

   from sentence_transformers import SentenceTransformer

   model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda")
   embeddings = model.encode_document(["The sky is blue.", "The sun is bright."])

On an RTX 3090 with Transformers 5.25.0, three Hub kernels ran during this call.

* `kernels-community/liger-kernels <https://huggingface.co/kernels/kernels-community/liger-kernels>`_
  applied RMSNorm to the hidden states and to the attention query and key vectors.
* `kernels-community/rotary <https://huggingface.co/kernels/kernels-community/rotary>`_
  applied rotary position embeddings (RoPE) to the query and key vectors.
* `kernels-community/activation <https://huggingface.co/kernels/kernels-community/activation>`_
  computed the SiLU activation in each feed-forward block.

The same selection happens when a :class:`~sentence_transformers.cross_encoder.model.CrossEncoder`
reranks passages or a :class:`~sentence_transformers.sparse_encoder.model.SparseEncoder`
or :class:`~sentence_transformers.multi_vector_encoder.model.MultiVectorEncoder` embeds them.
Each backbone layer uses a kernel if one is available for its device and otherwise
keeps its original implementation. To measure the difference on your own workload,
load the same model with ``use_kernels=False``. To disable automatic kernel selection
across models in a process, set ``USE_HUB_KERNELS=0``.

Kernel loading can still contact the Hub with ``local_files_only=True``.
Set ``HF_HUB_OFFLINE=1`` to use only cached kernels. If moving a model to CUDA
offline fails because a kernel is missing from the cache, reload the model
with ``use_kernels=False``.

.. note::

   With Transformers 5.20 through 5.24, kernels are opt-in. Install the optional
   dependencies with ``pip install "sentence-transformers[kernels]"`` and pass
   ``use_kernels=True`` when loading your model.

.. _backbone-kernel-benchmark:

Transformer backbone
--------------------

We timed ``encode_document`` with Qwen3-Embedding-0.6B on an RTX 3090 using 8,192
Natural Questions passages truncated to 256 tokens. Both orange curves use BF16 and the
same `unpadded FlashAttention 2 implementation <https://huggingface.co/kernels/kernels-community/flash-attn2>`_.
Only ``use_kernels`` changes between them, so the gap shows how much backbone kernels
contribute. The gray curve shows the same model in FP32 with SDPA and ``use_kernels=False`` as a reference.

.. figure:: img/qwen3-fa2-throughput.png
   :alt: Qwen3 encoding throughput on an RTX 3090 across batch sizes 2 to 1,024. The orange curves compare BF16 unpadded FlashAttention 2 with and without backbone kernels. The gray curve shows FP32 with SDPA and backbone kernels disabled.
   :width: 75%

   At batch size 64, enabling backbone kernels increased throughput from 284.6 to
   431.3 passages per second (+51.5%) with BF16 and unpadded FlashAttention 2.
   That gives about 4.9× the throughput of the FP32 baseline (87.7 passages per second).
   The FP32 curve ends at batch size 512 because the run at 1,024 spilled into system memory.

To reproduce the orange curves, load the model with ``model_kwargs={"attn_implementation": "flash_attention_2"}``
and toggle ``use_kernels``. For the gray curve, pass ``model_kwargs={"dtype": "float32", "attn_implementation": "sdpa"}``
and ``use_kernels=False``.

Multi-vector models
-------------------

A multi-vector encoder keeps a vector for each token, so producing the embeddings
is only part of the cost. Kernels can also help when you compare those vectors
with MaxSim or pool document tokens before storing them in an index.

.. _maxsim-kernel-scoring:

Accelerating MaxSim scoring
^^^^^^^^^^^^^^^^^^^^^^^^^^^

MaxSim finds the best-matching document token for each query token and sums
those matches into a single score. For a batch of queries and documents, the
matrix of token similarities can be much larger than the final score matrix.
On CUDA, `sentence-transformers/late-interaction-kernels <https://huggingface.co/kernels/sentence-transformers/late-interaction-kernels>`_
computes the maxima without storing that intermediate matrix. Calling
:meth:`model.similarity <sentence_transformers.multi_vector_encoder.model.MultiVectorEncoder.similarity>`
uses the fused scorer when `Triton <https://triton-lang.org/>`_ is available and the
provider supports the inputs. Otherwise it uses PyTorch scoring.

.. code-block:: python

   from sentence_transformers import MultiVectorEncoder

   model = MultiVectorEncoder("lightonai/mLateOn", device="cuda")

   queries = ["What is the capital of France?", "Which planet is known as the Red Planet?"]
   documents = ["Paris is the capital of France.", "Mars is known as the Red Planet."]

   query_embeddings = model.encode_query(queries)
   document_embeddings = model.encode_document(documents)

   scores = model.similarity(query_embeddings, document_embeddings)
   print(scores)
   # tensor([[ 9.6585,  9.3487],
   #         [11.2298, 11.5521]], device='cuda:0')

Each row contains one query's scores against the two documents. To average the
best matches over query tokens, load the model with ``similarity_fn_name="meanmaxsim"``.
With normalized token embeddings, this gives a score between -1 and 1.

With float32 embeddings, the fused CUDA kernel uses reduced precision, so documents with
nearly equal scores can swap rank. For float32 MaxSim scoring, load the model with ``use_kernels=False``.
You can also compare scores on the same embeddings by passing them directly to ``util.maxsim``,
which uses the PyTorch implementation.

The model's scoring choice also carries over to training. The loss below calls
``model.similarity`` to score negatives by default. To use a different scorer
just for training, pass ``similarity_fct`` to the loss.

.. code-block:: python

   from sentence_transformers.multi_vector_encoder.losses import CachedMultiVectorMultipleNegativesRankingLoss

   loss = CachedMultiVectorMultipleNegativesRankingLoss(model)

Accelerating token pooling
^^^^^^^^^^^^^^^^^^^^^^^^^^

You can also reduce the work MaxSim has to do by storing fewer vectors per document.
:class:`~sentence_transformers.multi_vector_encoder.modules.HierarchicalTokenPooling`
groups similar token vectors with Ward clustering and replaces each group with
its mean. When you pass the pooler to ``encode_document``, it inherits the model's
kernel settings and can use `sentence-transformers/ward-clustering <https://huggingface.co/kernels/sentence-transformers/ward-clustering>`_
to form the groups on CUDA. The pooler handles protected tokens, cluster means,
and output normalization as usual.

.. code-block:: python

   from sentence_transformers import MultiVectorEncoder
   from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling

   model = MultiVectorEncoder("lightonai/mLateOn", device="cuda")
   pooler = HierarchicalTokenPooling(pool_factor=2)

   documents = ["Paris is the capital of France.", "Mars is known as the Red Planet."]
   pooled_embeddings = model.encode_document(documents, token_pooling=pooler)

If you have already encoded your documents, you can pool their embeddings directly.
A new standalone pooler follows the installed Transformers version's default.

.. code-block:: python

   pooler = HierarchicalTokenPooling(pool_factor=2)
   pooled_embeddings = pooler.pool(document_embeddings)

We measured both ways of pooling on the first 5,000 `SciFact <https://huggingface.co/datasets/BeIR/scifact>`_
abstracts, including their titles. With `lightonai/mLateOn <https://huggingface.co/lightonai/mLateOn>`_
and ``pool_factor=2``, pooling reduced the index from 1,569,570 token vectors to 786,032.
The table shows how much time the Ward kernel saved when pooling those embeddings
on their own and when pooling as part of encoding.

.. list-table:: Time for 5,000 documents (bf16, batch size 32, RTX 3090)
   :header-rows: 1

   * - Operation
     - Without kernels (fastcluster)
     - Ward kernel
   * - Pooling existing embeddings
     - 7.00s
     - 1.02s
   * - Encoding and pooling
     - 23.14s
     - 18.91s

Pooling existing embeddings was about 6.9 times faster. When encoding was included,
the same optimization reduced total time by 18%. To make this comparison on your
own documents, pass ``use_kernels=False`` to the pooler to disable just the Ward
kernel. A pooler can also take its own ``kernel_config`` to enable a specific provider.
These settings take precedence over the model's, including when the pooler is used
with :class:`~sentence_transformers.multi_vector_encoder.losses.MultiVectorTokenPoolingLoss`.

Choosing your own kernels
-------------------------

To load kernels from a repository you specify, use a version of Transformers
that includes `per-device kernel mappings <https://github.com/huggingface/transformers/pull/52135>`_.
With earlier versions, omit ``kernel_config`` to use the default providers.

Suppose you want to try your own CUDA implementation of RMSNorm on the Qwen3
encoder from the benchmark. A :class:`~transformers.KernelConfig` lets you
map that one operation to your Hub repository. Passing the configuration enables
kernels, and layers you leave out of the mapping keep their defaults.

.. code-block:: python

   from transformers import KernelConfig

   from sentence_transformers import SentenceTransformer

   kernel_config = KernelConfig({
       "RMSNorm": {
           "cuda": (
               "your-organization/your-kernels:RMSNorm",
               {"version": 1, "trust_remote_code": True},
           ),
       },
   })
   model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", kernel_config=kernel_config)

Here ``"RMSNorm"`` is the operation that Qwen3 registers with Transformers. The
``cuda`` entry identifies the repository, class, and version to load for that
operation. By setting ``trust_remote_code=True``, you allow code from your
repository to run even if your organization is outside the Hub's list of
`trusted kernel publishers <https://huggingface.co/docs/kernels/security#trusted-publishers>`_.

You can use the same mapping syntax for multi-vector scoring and pooling by
choosing the corresponding operation name below. The
`Transformers kernel loading guide <https://huggingface.co/docs/transformers/main/en/kernel_doc/loading_kernels#kernelconfig>`_
describes additional mapping options.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Operation name
     - What it controls
   * - Backbone layer names, such as ``RMSNorm``
     - Transformer layers, configured through Transformers' kernel integration.
   * - ``STMaxSim``
     - All-pairs scores from ``model.similarity``.
   * - ``STMaxSimPairwise``
     - Aligned-pair scores from ``model.similarity_pairwise``.
   * - ``STWardClustering``
     - Ward clustering in hierarchical token poolers that inherit model settings.

If you want to configure the backbone independently of scoring and pooling,
pass ``use_kernels`` or ``kernel_config`` through ``model_kwargs``. For example,
loading a multi-vector model with ``model_kwargs={"use_kernels": False}`` disables
backbone kernels while MaxSim and Ward pooling follow the model's top-level setting.

.. tip::

   To choose the backbone's attention implementation, set ``attn_implementation``
   in ``model_kwargs``, as in the Qwen3 benchmark. Depending on your model and
   hardware, you can select ``"sdpa"``, ``"flash_attention_2"``, or a Hub kernel
   such as ``"kernels-community/flash-attn2"``.

Reloading a model
-----------------

Kernel choices are resolved when you load a checkpoint, so someone loading
your saved model gets the defaults for their Transformers version and device.
To keep using the custom RMSNorm kernel from the example, pass the same
``kernel_config`` when you reload the model.

.. code-block:: python

   model.save_pretrained("my_model")
   model = SentenceTransformer("my_model", device="cuda", kernel_config=kernel_config)
