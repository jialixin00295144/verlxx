---
myst:
  heading_anchors: 6
---

# NPU Advanced Features Guide

> This document introduces the advanced features and optimization capabilities of the Ascend NPU in the verl ecosystem as a reference for developers.
>
Last updated: 05/13/2026.

---

## Table of Contents

- [NPU Advanced Features Guide](#npu-advanced-features-guide)
  - [Table of Contents](#table-of-contents)
  - [1. Inference Backend Advanced Features](#1-inference-backend-advanced-features)
    - [1.1 vLLM Inference Backend](#11-vllm-inference-backend)
    - [1.2 SGLang Inference Backend](#12-sglang-inference-backend)
      - [Advanced Parameter Configuration](#advanced-parameter-configuration)
  - [2. Training Backend Advanced Features](#2-training-backend-advanced-features)
    - [2.1 FSDP Training Backend](#21-fsdp-training-backend)
    - [2.2 Megatron Training Backend](#22-megatron-training-backend)
      - [MindSpeed Monkey Patch Framework Principles](#mindspeed-monkey-patch-framework-principles)
      - [Megatron Advanced Parameter Configuration](#megatron-advanced-parameter-configuration)
        - [Memory and Computation Optimization](#memory-and-computation-optimization)
        - [Fused Operator Acceleration](#fused-operator-acceleration)
        - [Pipeline Parallelism Optimization](#pipeline-parallelism-optimization)
        - [Weight Management](#weight-management)
  - [3. Performance Optimization Features](#3-performance-optimization-features)
    - [3.1 Memory Optimization](#31-memory-optimization)
    - [3.2 Computation Acceleration](#32-computation-acceleration)
    - [3.3 Parallelism Strategies](#33-parallelism-strategies)
  - [4. Mixture of Experts (MoE) Features](#4-mixture-of-experts-moe-features)
    - [vLLM/SGLang Inference MoE Support](#vllmsglang-inference-moe-support)
    - [Megatron Training MoE Support](#megatron-training-moe-support)
  - [5. Limitations and Precautions](#5-limitations-and-precautions)
  - [Appendix: Parameter Quick Reference](#appendix-parameter-quick-reference)
    - [Inference Backend Parameter Quick Reference](#inference-backend-parameter-quick-reference)
    - [Training Backend Parameter Quick Reference](#training-backend-parameter-quick-reference)

---

## 1. Inference Backend Advanced Features

Currently, verl supports two mainstream inference backends, vLLM and SGLang, and both can run on the Ascend NPU. The following lists the advanced feature parameters that each backend supports.

### 1.1 vLLM Inference Backend

Ascend NPU supports the vLLM inference backend through the **vllm-ascend plugin**. This plugin follows [RFC](https://github.com/vllm-project/vllm/issues/11162) and provides a pluggable interface to decouple the Ascend NPU from vLLM.

---

### 1.2 SGLang inference backend

Ascend supports related features through continuous development and maintenance by the SGLang community. These features involve the following core components:

| Component | Description |
|:---|:---|
| [sgl_kernel_npu](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/sgl_kernel_npu/README.md) | A collection of optimized inference kernels for Ascend NPU, including attention mechanisms, normalization, activation functions, LoRA adapters, and so on |
| [deepep](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md) | The Ascend implementation of DeepEP, providing highly optimized expert parallelism (EP) communication kernels for MoE models |

#### Advanced Parameter Configuration

| SGLang parameter | Corresponding verl general parameter | Description |
|:---|:---|:---|
| `attention_backend` | `actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend` | **Attention backend selection** — Set to `ascend` on the NPU to invoke the Ascend optimized kernel |
| `quantization` | `actor_rollout_ref.rollout.engine_kwargs.sglang.quantization` | **Quantization support** — Supports model quantization loading and inference |

> For more SGLang NPU feature parameters, refer to the [SGLang community NPU feature support documentation](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/ascend_npu_support_features).

---

## 2. Advanced Training Backend Features

### 2.1 FSDP Training Backend

Ascend NPU provides FSDP support capabilities through `torch_npu`.

### 2.2 Megatron Training Backend

Megatron is a model parallelism training framework introduced by NVIDIA. To run it on an NPU, you must install **MindSpeed** to provide underlying support. MindSpeed uses the **Monkey Patch** technology to seamlessly replace key Megatron components, achieving NPU adaptation.

#### MindSpeed Monkey Patch Framework Principles

**Trigger entry point:**

```python
from mindspeed.megatron_adaptor import repatch
```

**Call chain:**

```text
repatch
├── Execute the megatron_adaptor.py module import
├── Import the features_manager module
├── Execute mindspeed/features_manager/__init__.py
├── The @AutoExecuteFunction decorator is triggered
├── patch_features() is automatically executed
└── Perform the apply_features_pre_patches and apply_features_patches operations
```

**Core components:**

| Component | Responsibility |
|:---|:---|
| `Patch` class | Implements dynamic replacement of functions and classes, and supports multi-layer decorator stacking |
| `parse_path()` | Dynamic module import and creation |
| `MindSpeedPatchesManager` | Global singleton that manages all patch registrations |
| `MindSpeedFeature` | Feature base class; each feature integrates the patch system through inheritance |

#### Megatron Advanced Parameter Configuration

##### Memory and Compute Optimization

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.override_transformer_config.deallocate_pipeline_outputs` | **Pipeline output deallocation** — Releases output data after tensors are sent to the next PP stage, reducing the device memory peak. The default is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity` | **Recomputation granularity control** — Optional values are `full` / `selective` / `none`. `full` recomputes the entire Transformer layer, and `selective` recomputes only the core attention part. The default is `none`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method` | **Recomputation method** — Requires `recompute_granularity=full`. Optional values are `uniform` / `block`. The default is `None`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers` | **Number of recomputation layers** — Requires `recompute_granularity=full`. A larger value reduces device memory usage but increases computation cost. The value must be divisible by the number of model layers in the current process. |

##### Fused operator acceleration

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn` | **Flash Attention** — Specifies whether to use Flash Attention to accelerate attention computation. The default value is `true`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb` | **Fused Rotary Position Embedding** — Uses fused operators to accelerate RoPE computation. The default value is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu` | **Fused SwiGLU** — Uses fused operators to accelerate SwiGLU. The default value is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.persist_layer_norm` | **Persistent LayerNorm** — Uses a persistent strategy to optimize LayerNorm. The default value is `False`. |

##### Pipeline Parallelism Optimization

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.override_transformer_config.account_for_loss_in_pipeline_split` | **Loss layer pipeline split** — Treats the loss layer as a standard Transformer layer for splitting. The default is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.account_for_embedding_in_pipeline_split` | **Embedding layer pipeline split** — Treats the input embedding layer as a standard Transformer layer for splitting. The default is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.num_layers_in_first_pipeline_stage` | **Number of layers in the first stage** — Specifies the number of layers in the first pipeline stage. The default is `none`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.num_layers_in_last_pipeline_stage` | **Number of layers in the last stage** — Specifies the number of layers in the last pipeline stage. The default is `none`. |

##### Weight Management

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.use_mbridge` | **Megatron-Bridge weight conversion** — Currently, this must remain `True`. |
| `actor_rollout_ref.actor.megatron.use_dist_checkpointing` | **Distributed checkpoint** — Saves and loads weights in distributed format. The default value is `False`. |
| `actor_rollout_ref.actor.megatron.dist_checkpointing_path` | **Distributed weight path** — The load path for the distributed checkpoint. The default value is `null`. |

---

## 3. Performance Optimization Features

### 3.1 Memory Optimization

| Feature | Inference/Training | Description |
|:---|:---|:---|
| KV Cache dynamic release (`free_cache_engine`) | Inference (vLLM) | Automatically offloads the KV Cache after the generation phase; enabled by default |
| Memory saving mode (`enable_memory_saver`) | Inference (SGLang) | Supports dynamic device memory release and restoration; verl defaults to `True` |
| Parameter CPU offloading (`param_offload`) | Training (FSDP/Megatron) | Offloads model weights to the CPU |
| Optimizer CPU offloading (`optimizer_offload`) | Training (FSDP/Megatron) | Offloads optimizer states to the CPU |
| Chunked entropy computation (`entropy_from_logits_with_chunking`) | Training (FSDP) | Computes entropy in chunks to reduce peak device memory |
| Entropy computation chunk size (`entropy_from_logits_chunk_size`) | Training (FSDP) | The chunk size for entropy computation |
| Entropy computation recomputation (`entropy_checkpointing`) | Training (FSDP) | Enables recomputation for entropy computation |
| Pipeline output deallocation (`deallocate_pipeline_outputs`) | Training (Megatron) | Releases passed tensors in pipeline parallelism scenarios |
| Activation recomputation (`recompute_granularity`) | Training (Megatron) | Supports three granularity levels: full, selective, and none |

### 3.2 Compute Acceleration

| Feature | Inference/Training | Description |
|:---|:---|:---|
| Chunked prefill (`enable_chunked_prefill`) | Inference (vLLM) | Large prefill is chunked and processed with decode batches |
| Prefix caching (`enable_prefix_caching`) | Inference (vLLM) | Automatically caches shared prefixes to reduce redundant computation |
| Flash Attention | Training (Megatron) | Uses Flash Attention to accelerate attention computation, enabled by default |
| Fused rotary position embedding (`use_fused_rotary_pos_emb`) | Training (Megatron) | Fused operators accelerate RoPE |
| Fused SwiGLU (`use_fused_swiglu`) | Training (Megatron) | Fused operators accelerate the SwiGLU activation function |
| Persistent LayerNorm (`persist_layer_norm`) | Training (Megatron) | Optimizes the LayerNorm execution strategy |
| Group GEMM (`moe_grouped_gemm`) | Training (Megatron) | Group GEMM optimization for MoE scenarios |

### 3.3 Parallelism Strategy

| Parallelism Type | vLLM | SGLang | FSDP | Megatron | Description |
|:---|:---|:---|:---|:---|:---|
| Data Parallelism (DP) | ✅ | ✅ | ✅ | ✅ | Data dimension parallelism |
| Tensor Parallelism (TP) | ✅ | ✅ | — | ✅ | Intra-layer tensor splitting |
| Pipeline Parallelism (PP) | — | — | — | ✅ | Inter-layer pipeline splitting |
| Expert Parallelism (EP) | ✅ | ✅ | — | ✅ | MoE expert dimension parallelism |
| Sequence Parallelism (SP/Ulysses) | ✅ | ✅ | ✅ | ✅ | Sequence dimension splitting, supports long sequences |
| Context Parallelism (CP) | ✅ | — | — | ✅ | Context parallel processing |

---

## 4. Mixture of Experts (MoE) Features

### MoE Support for vLLM/SGLang Inference

- **Expert Parallelism (EP)** — assigns different experts to different NPU devices by configuring the `ep_size` parameter
- SGLang provides highly optimized EP communication kernels through [deepep](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md)

### Megatron Training MoE Support

| verl parameters | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.expert_model_parallel_size` | Expert parallelism (EP) size, default `1` |
| `actor_rollout_ref.actor.megatron.expert_tensor_parallel_size` | TP extends EP size, default `null` |
| `actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm` | **Group GEMM** — Uses Group GEMM to optimize expert computation in MoE scenarios, default `False` |
| `actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype` | **Routing data type** — The data type for routing and weighted average of expert outputs, options are `fp32`/`fp64`, default `fp32`, improves stability in multi-expert scenarios |

---

## 5. Limitations and Precautions

1. **Differences between FSDP1 and FSDP2**
   - `forward_prefetch` and `use_orig_params` are only applicable to FSDP1
   - FSDP2 is the default recommended version. For API support, refer to [Ascend PyTorch Version Description](https://www.hiascend.com/document/detail/zh/Pytorch/730/apiref/PyTorchNativeapi/docs/zh/native_apis/pytorch_2-7-1/torch-distributed-fsdp.md)

2. **Recomputation parameter dependencies**
   - `recompute_method` takes effect only when `recompute_granularity='full'`
   - `recompute_num_layers` takes effect only when `recompute_granularity='full'`
   - When `recompute_method='uniform'`, `recompute_num_layers` indicates the number of Transformer layers in each recomputation unit, and must be divisible by the number of model layers in the current process

3. **SGLang NPU-specific configuration**
   - `attention_backend` must be set to `ascend` to invoke the Ascend optimized kernel
   - `enable_memory_saver` is enabled by default in verl, requiring no additional configuration

---

## Appendix: Parameter Quick Reference

### Inference Backend Parameter Quick Reference

| Parameter category | vLLM parameter | SGLang parameter | verl general parameter |
|:---|:---|:---|:---|
| Model path | `model_path` | `model_path` | `actor_rollout_ref.model.path` |
| Device memory control | `gpu_memory_utilization` | `mem_fraction_static` | `actor_rollout_ref.rollout.gpu_memory_utilization` |
| Graph mode | `enforce_eager` | `disable_cuda_graph` | `actor_rollout_ref.rollout.enforce_eager` |
| Quantization | `quantization` | `quantization` | `actor_rollout_ref.rollout.engine_kwargs.{vllm,sglang}.quantization` |
| Maximum sequence length | `max_model_len` | — | `actor_rollout_ref.rollout.max_model_len` |
| Maximum concurrency | `max_num_seqs` | `max_running_requests` | `actor_rollout_ref.rollout.max_num_seqs` |
| Tokenizer | `skip_tokenizer_init` | `skip_tokenizer_init` | `actor_rollout_ref.rollout.skip_tokenizer_init` |
| Remote code | `trust_remote_code` | `trust_remote_code` | `actor_rollout_ref.model.trust_remote_code` |
| TP parallelism | `tp_size` | `tp_size` | `actor_rollout_ref.rollout.tensor_model_parallel_size` |
| DP parallelism | `dp_size` | `dp_size` | `actor_rollout_ref.rollout.data_parallel_size` |
| EP parallelism | `ep_size` | `ep_size` | `actor_rollout_ref.rollout.expert_parallel_size` |

### Training Backend Parameters Quick Reference

| Parameter category | FSDP parameter | Megatron parameter |
|:---|:---|:---|
| Parameter offload | `fsdp_config.param_offload` | `megatron.param_offload` |
| Optimizer offload | `fsdp_config.optimizer_offload` | `megatron.optimizer_offload` |
| Sequence parallelism | `ulysses_sequence_parallel_size` | `context_parallel_size` |
| Flash Attention | — | `override_transformer_config.use_flash_attn` |
| Recomputation granularity | — | `override_transformer_config.recompute_granularity` |
| Distributed checkpoint | — | `use_dist_checkpointing` |
