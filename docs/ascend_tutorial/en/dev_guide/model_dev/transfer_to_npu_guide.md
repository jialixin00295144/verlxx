# Guide to Migrating Models to the NPU

Last updated: 05/14/2026

This article provides complete practical experience for migrating from a GPU to an NPU or independently adapting models on an NPU. It covers the entire process, including preliminary preparation, component integration, precision alignment, performance optimization, and long-running evaluation.

## 1. Preliminary preparation

Set up a basic running environment that supports NPU operation to ensure that models load correctly and datasets are read smoothly. This serves as the foundation for subsequent migration, debugging, and running services.

### 1.1 Software and Hardware Environment and Dependency Configuration

Refer to the official documentation [Ascend Installation Guide](../../get_start/install_guidance.rst). If the versions of the inference engines vLLM and vllm_ascend, and the training engines Megatron, MindSpeed, and transformers that the model depends on differ from those in the tutorial, **the actual adapted versions of the model take precedence**.

### 1.2 Model Weights

BF16 is the **default mixed precision training data type** for training backends such as FSDP and Megatron in the verl framework. The Ascend NPU environment uniformly uses **BF16** as the baseline precision format, and weights must be aligned and dequantized to BF16. Currently, A2 and A3 products **do not support FP8 precision training** and only support BF16 precision; future versions of the Ascend 950PR&950DT products will provide FP8 low-precision training capabilities.

### 1.3 Data Preparation

Preprocess the dataset into parquet format by following [Prepare Data for Post-Training](https://verl.readthedocs.io/en/latest/preparation/prepare_data.html): (1) Ensure that it contains the necessary fields for calculating reinforcement learning rewards; (2) This enables faster data reading.

## 2. Connecting and debugging all components

The verl framework adopts a decoupled architecture that separates the inference engine, training engine, and weight synchronization bridge (Checkpoint Engine). This design enables deep separation of computation and data, providing a flexible extension foundation for migrating and adapting models to Ascend NPU. When migrating and adapting models on NPU, we recommend first completing the individual adaptation and verification of each component, including the inference engine, training engine, and Megatron-Bridge. After each component runs stably, proceed with the integration and debugging of the entire verl pipeline. For specific feature support of different verl inference and training backends on Ascend NPU, refer to the [Ascend Backend Features Guide](../../feature_support/ascend_backend_features.md).

### 2.1 Inference Engine Adaptation

The verl inference engine adopts a layered architecture design. Through abstract interfaces and the factory pattern, it flexibly supports multiple mainstream inference backends such as vLLM and SGLang. When migrating and adapting from GPU to NPU, follow the recommended process below to adapt the inference engine:

Before running the full verl pipeline on the NPU, refer to the official model deployment tutorials for [vllm-ascend](https://github.com/vllm-project/vllm-ascend/tree/main/docs/source/tutorials/models) and [sglang](https://github.com/sgl-project/sglang/tree/main/docs/docs/basic_usage). Prioritize getting the **single-instance inference pipeline** working. Fully verify **basic inference functions** including model loading and initialization, tokenizer loading, single-turn and batch generation, stop word termination, and long-context inference. After the underlying inference engine is stable and available, integrate it into the verl training workflow.

### 2.2 Training Engine Selection and Adaptation

The verl mainline code abstracts the training engine into the `Engine` class. It decouples the scheduling logic from the underlying training implementation through a standardized interface layer. This architectural design supports the flexible, plug-and-play integration of multiple training backends such as FSDP and Megatron. You do not need to modify the verl core algorithms and scheduling logic, which significantly reduces migration and adaptation costs.

The NPU automatically detects devices through the `is_npu_available` interface and applies the corresponding NPU device adaptation patches. You can switch the training backend to FSDP or Megatron by configuring model_engine=fsdp/megatron. The system automatically loads the NPU adaptation logic for the corresponding backend without requiring additional code modifications. verl provides adaptation and optimization for Megatron on the Ascend NPU. For specific feature configurations, refer to the [MindSpeed-verl documentation](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/verl.md).

### 2.3 Megatron-Bridge Adaptation

Megatron-Bridge is mainly used in the verl framework to perform bidirectional conversion between HuggingFace weights (used by the inference engine) and mcore weights (required by Megatron-Core). You can enable this feature through the following configuration:

```text
actor_rollout_ref.actor.megatron.use_mbridge=True
```

Megatron-Bridge natively supports many mainstream model structures in the community. For the supported list, refer to [supported model](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/docs/models/README.md). When performing model migration and adaptation in an Ascend NPU environment, you can complete the basic configuration based on existing community capabilities. However, some special model structures and scenarios still require additional customized adaptation.

This section uses the DSA (DeepSeek Sparse Attention) sparse attention structure as an example to introduce the method for customized adaptation. Ascend MindSpeed supports the DSA capability based on the absorption matrix. This feature requires splitting the original `linear_kv_up_proj` operator in Megatron into two independent operators: `linear_k_up_proj` and `linear_v_up_proj`. The weights required for the splitting need to be generated by converting from the HuggingFace-format `self_attn.kv_b_proj.weight`. However, the aforementioned native PR does not support this operator splitting logic.

Therefore, you need to manually modify and adapt the relevant weight conversion logic to ensure that the absorption matrix can be properly loaded and activated. Only when the absorption matrix is available can you properly enable the [sparse\_flash\_attention](https://gitcode.com/cann/ops-transformer/tree/master/attention/sparse_flash_attention) and [lightning\_indexer](https://gitcode.com/cann/ops-transformer/tree/master/attention/lightning_indexer) fusion operators. By introducing these two fusion operators, you can significantly reduce memory access frequency, optimize memory usage, and improve computational performance. This ultimately achieves improved operational efficiency and reduced resource overhead in large model training and inference pipelines.

### 2.4 Full Network Functionality Integration

Complete the inference engine adaptation verification and training engine adaptation development. Refer to [Training Configuration Parameters and Metrics Description](parameter_and_metrics.md) to configure the relevant parameters of the inference engine and training engine based on actual business requirements. Complete the verl full-network function integration to ensure stable operation of the entire process.

## 3. Precision Alignment

Troubleshooting precision issues in reinforcement learning for large language models (LLMs) is complex and involves many factors. Various precision issues are usually introduced by problems in the **training phase, inference phase, and training-inference consistency**. **Precision alignment** is crucial for ensuring a reproducible training process and debuggable issues.

For precision alignment during the training and inference phases, refer to the official documentation: [Precision Alignment Guide](../precision_analysis/precision_alignment.md). Therefore, this section does not reiterate the basic alignment process. Instead, it **focuses on training-inference consistency scenarios**, using the msprobe precision tool to perform precision alignment practices and troubleshoot issues.

### 3.1 Precision Monitoring Configuration

After the entire network runs successfully, enable the precision monitoring parameter by setting `actor_rollout_ref.rollout.calculate_log_probs=True`. During training, focus on observing the following key metrics to determine the training-inference consistency and model training stability:

* **Training and inference consistency reference metrics**:
  * `training/rollout_probs_diff_mean` (mean of rollout probability difference): When the model is converging normally, it is recommended to keep this metric below 0.01. If the value consistently exceeds 0.01 or deviates significantly from the GPU baseline, you can identify a training and inference precision anomaly.
  * `training/rollout_probs_diff_max` (maximum of rollout probability difference).
  * `training/rollout_actor_probs_pearson_corr` (Pearson correlation coefficient between rollout and actor probabilities).
* **Model training stability metrics**:
  * `actor/grad_norm`: Monitor whether it shows an overall downward trend to determine whether the model training is converging normally.

In addition, the configuration parameter `trainer.rollout_data_dir=./rollout_dump/` saves intermediate rollout results during training. By manually checking the exported rollout data, you can verify whether the model responses meet expectations. You can also check for garbled text or repeated answers to further confirm that the inference engine is adapted correctly.

### 3.2 Collect Precision Data

When training/rollout_probs_diff_mean exceeds the reasonable threshold of 0.01 or deviates significantly from the GPU baseline, use the [msprobe](../../../en/dev_guide/precision_analysis/precision_debugger.md) precision tool to collect data for root cause analysis.

### 3.3 Troubleshooting and Alignment Practices for Training and Inference Discrepancies

After data collection is complete, read the `construction.json` file first to compare data at the module level. Ensure that the input data of `layer.0.input_layernorm` is completely consistent. Then, verify the data module by module and layer by layer to locate where the training and inference outputs first become inconsistent.

For large-scale models, minor numerical differences accumulate and amplify layer by layer, leading to significant differences between training and rollout results. In some cases, the output probability of the same token can be 0 during training and 1 during rollout. Therefore, you must align every difference point to be exactly equal as much as possible.

After you locate the difference node, determining the adaptation and modification plan is also a key challenge. Various open-source communities in the industry have multiple different implementations for related modules. To ensure the correctness of the model implementation logic, refer to authoritative source code and technical reports to determine the final alignment plan.

#### 3.3.1 Common Training and Inference Inconsistencies

In large model reinforcement learning practice, you can categorize the typical root causes of training-inference inconsistency into the following five categories:

1. **Inconsistent framework implementations**: This is caused by different implementation logic between training and inference frameworks. Sometimes the inconsistency is "semantically correct" (for example, different operator splitting methods that are mathematically equivalent). Sometimes it is "semantically incorrect" (for example, a missing scaling factor or an extra operation). You need to strictly verify this by combining the source code with technical reports.
2. **Precision type differences**: For example, the training side uses BF16 throughout, while the inference side implicitly upcasts to FP32 for computation in sensitive operators such as normalization and then downcasts, causing truncation errors.
3. **Inconsistent hyperparameters**: For example, the hardcoded `eps` value in the LayerNorm module is not unified.
4. **Parallelism strategies**: Tensor parallelism during training versus continuous batching during inference causes differences in floating-point accumulation order.
5. **Randomness control**: Implementation deviations of Dropout and sampling strategies between the training and inference phases.

The following lists typical real-world cases of training and inference inconsistencies encountered during the migration and adaptation of the GLM-5 model.

#### 3.3.2 Case 1: Inconsistent framework implementation of the FFN activation function

Compare sequentially from top to bottom, and identify that the output is inconsistent at the MLP activation function of the first layer.

The inference side already uses the NPU-optimized `npu_swiglu` fused operator, but the training side still executes the native GLU small operator implementation.

* **Root cause**: Although the `swiglu` enable configuration has been added to the verl parameters, Megatron-Bridge did not explicitly configure `provider.bias_activation_fusion=True` in the NPU adaptation PR. As a result, the code did not enter the NPU fused operator branch.
* **Fix**: Add a configuration item in Megatron-Bridge to ensure that the training side correctly calls the fused operator:

  ```
  +actor_rollout_ref.actor.megatron.override_transformer_config.swiglu=True \
  +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=True \
  ```

#### 3.3.3 Case 2: The precision of indexer_k_norm is inconsistent with hyperparameters

During the strict alignment process, an inconsistency between the precision type and the hyperparameter was found at `indexer_k_norm`:

* **Precision difference**: On the inference side, LayerNorm performs a precision upcast to FP32 `F.layer_norm( x.float(), (self.dim,), self.weight, self.bias, self.eps).type_as(x)`, while the training side Megatron implementation uses BF16. The minor difference accumulates across multiple layers and cannot be ignored.
* **Fix**: Unify the training side code by adding precision upcast and downcast operations.
* **Hyperparameter difference**: On the GLM5 inference side, vLLM inherits the DeepSeek-V3.2 logic, and the EPS value of `k_norm` is hardcoded to `1e-6`. The training engine and the official technical report uniformly use `1e-5`.
* **Fix**: Modify the EPS on the inference side to `1e-5` to align with the training side.

```
self.k_norm=LayerNorm(self.head_dim,eps=1e-6 -> 1e-5)
```

#### 3.3.4 Case 3: Missing and redundant logic in the lightning_indexer module

Troubleshooting revealed that the implementation of the lightning_indexer module is inconsistent between the training and inference sides, specifically as follows:

* **Missing (inference-side omission)**: The inference side is missing the scaling logic for `weights`. The standard implementations on the Megatron training side, slime, and transformers all include this scaling. Therefore, it is added on the inference side to align the forward pass:

```
weights, _ = self.weights_proj(x)
+weights = weights * (self.n_head**-0.5) * (self.head_dim**-0.5)
```

* **Redundancy (extra erroneous implementation on the training side)**: The Megatron implementation on the training side includes an extra `rotate_activation` (Hadamard transform). Extensive review confirms that this operation is specifically for quantization scenarios and is an erroneous implementation in BF16 format. Based on [Transformer PR#45017](https://github.com/huggingface/transformers/pull/45017), this redundant logic has been removed from the training side.

```
class DSAIndexer(MegatronModule):
    def forward_with_scores(
-        q = rotate_activation(q)
-        k = rotate_activation(k)
```

### 3.4 General Routing Stability Solution for Large MoE Models

In a typical reinforcement learning (RL) training workflow, you use efficient inference engines such as vLLM to sample data. Then, you send the sampled data to training frameworks such as Megatron to optimize model training.

For regular dense models, implementation and environment differences between inference and training frameworks only cause slight numerical deviations. However, **large-scale MoE models** drastically amplify this problem. The root cause is the MoE dynamic routing mechanism. Minor differences in framework implementations and running environments can route the same input token to completely different expert combinations, causing entirely different computation paths.

This inconsistency in routing decisions may cause instability in the RL training of MoE models. It makes the "experience" obtained from the inference phase completely different for the training phase, distorting the optimization signal and ultimately leading to catastrophic consequences.

To address this common problem, the industry has introduced the **Routing Replay** mechanism. Its core idea is to lock expert routing paths at specific stages. This shields routing decisions from minor perturbations, thereby ensuring the stability of model training. Currently, the mainstream variants include R2 and R3:

* **(1) Vanilla Routing Replay (R2)**: (corresponding to `actor_rollout_ref.actor.megatron.router_replay.mode="R2"`; for VeOmni, it is `actor_rollout_ref.actor.veomni.router_replay.mode="R2"`)

  * **Mechanism**: In the gradient update phase, the expert paths calculated by the training engine in the previous sampling phase are reproduced.
  * **Purpose**: This mainly mitigates the impact of **policy staleness** on routing. As the policy updates, the routing calculated in the current forward propagation may be inconsistent with the routing when the old data was generated. R2 maintains the coherence of the optimization signal by replaying the old routing.
* **(2) Rollout Routing Replay (R3)**: (corresponds to `actor_rollout_ref.actor.megatron.router_replay.mode="R3"`)

  * **Mechanism**: It captures the routing distribution of the inference engine during sequence generation, and replays it directly into the training engine.
  * **Effect**: It simultaneously resolves the two problems of **training-inference skew** and **policy staleness**. It ensures that the expert paths used for loss calculation during training are absolutely consistent with those during actual inference generation.

Therefore, whether for R2 that focuses on mitigating strategy staleness or R3 that achieves full-link alignment, the Routing Replay mechanism effectively bridges the routing gap between inference and training frameworks. In the training-inference consistency alignment of **large-scale MoE models**, this mechanism has become a core means to ensure accuracy alignment and training stability. Currently, mainstream large language models such as DeepSeek-V3.2, GLM-5, and MiMo-V2 have all adopted the Routing Replay technology in R3 mode.

Therefore, for large-scale MoE models, the R3 mode with more thorough alignment is generally recommended in actual configurations:

```
actor_rollout_ref.actor.megatron.router_replay.mode="R3" \
actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
```

For the VeOmni backend, use `actor_rollout_ref.actor.veomni.router_replay.mode="R3"` instead. The top-level `actor.router_replay` has been removed and is no longer effective.

## 4. Performance Optimization

When optimizing large model RL (reinforcement learning) training performance on Ascend NPUs, refer to the official documentation for basic configuration tuning: [perf_tuning.rst](https://github.com/verl-project/verl/blob/04833f01/docs/perf/perf_tuning.rst). To achieve more efficient optimization, follow the standardized process of **data collection → bottleneck identification → configuration tuning → iterative validation**. This process significantly improves the throughput of core stages such as Rollout, Reward, and Update, while effectively alleviating resource idling and load imbalance issues. For specific operations of performance analysis and tuning, strictly refer to the following official guidance:

1. [Ascend Performance Analysis Guide](../performance/ascend_performance_analysis_guide.md)
2. [Profiling Collection Guide](../performance/ascend_profiling.rst)

### 4.1 Inference Performance Optimization

The rollout phase is the core inference stage in large language model (LLM) reinforcement learning (RL) training. Its inference time accounts for the vast majority of the entire training process. The following are common performance optimization methods for this phase:

1. **Enable graph mode**: Graph mode compiles and optimizes the entire computation graph in advance. It enables deep optimizations such as operator fusion, memory reuse, and constant folding, significantly improving execution efficiency.
2. **CPU core binding to accelerate operator dispatch**: CPU core binding can improve operator dispatch efficiency. Since vllm-ascend v0.18.0rc1, this capability is enabled by default on ARM-based Ascend servers.
3. **Configure the HCCL communication algorithm to AIV mode**: Set the environment variable `HCCL_OP_EXPANSION_MODE` to `AIV` mode. This specifies that the orchestration and expansion logic of the communication algorithm runs on the Vector Core computing unit on the device side.
4. **Enable asynchronous scheduling**: This eliminates the gap between two consecutive execute_model executions by the Worker. The Worker can directly obtain the completed SchedulerOutput for model inference without blocking to wait for scheduling.

The corresponding configuration parameters are as follows:

```
# Enable graph mode
actor_rollout_ref.rollout.enforce_eager=False
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[2, 4, 8, 16, 24, 32]"
# CPU binding
++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=True
# Enable asynchronous scheduling
++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True
```

### 4.2 Training Performance Optimization

The Update phase of large language model (LLM) reinforcement learning (RL) training is characterized by large variance in sequence lengths and high device memory consumption. In addition to basic operator fusion, you also need to combine sequence parallelism with device memory-computation tradeoff strategies to break through the bottleneck. For common training performance optimization features, refer to the [MindSpeed-verl documentation](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/verl.md) to enable them. Core optimization methods include:

1. **Operator fusion**: Enable fused operators such as RoPE, SwiGLU, RMSNorm, and DSA. Operator fusion reduces computing overhead and device memory, improving training efficiency.
2. **Remove padding**: In RL training, the lengths of responses vary. Traditional padding strategies cause significant wasted computation. After you enable Remove padding, you can pack multiple short sequences to fill the Tensor, greatly improving the utilization of NPU computing units (MFU).

## 5. Evaluation and Verification

After training is complete, evaluate and verify the target dataset to ensure that the business performance of the migrated model meets the standard. The evaluation steps for different models are the same. The following uses GLM-5 as an example to detail the evaluation process (using the AISBenchmark tool, which supports evaluating multiple inference backends such as vLLM and SGLang).

The evaluation used the math dataset aime2025 and the graduate-level professional science dataset gpqa to verify that scores increase in the target direction and that catastrophic knowledge forgetting does not occur in unrelated directions.

### 5.1 Installing aisbench

```shell
git clone https://gitee.com/aisbench/benchmark.git
cd benchmark
pip install -e .
```

### 5.2 Download the evaluation dataset

```shell
# On the Linux server, at the root path of the tool
cd path/to/benchmark/ais_bench/datasets
wget http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/aime2025.zip
unzip aime2025.zip
rm aime2025.zip
```

### 5.3 Modify the AISBench configuration code to enable vLLM/SGLang inference evaluation

Open the benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py file. This is the inference evaluation configuration file. Ensure that the output length `max_out_len` matches the training `data.max_response_length`.

```python
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr='vllm-api-general-chat',
        path="/path/to/GLM-5", # Change to the GLM-5 model path
        model="GLM-5",
        stream=True,
        request_rate = 0,
        use_timestamp=False,
        max_seq_len=2048,
        retry = 2,
        api_key="",
        host_ip = "localhost", # IP address of the inference service
        host_port = 12890 , # Port of the inference service
        max_out_len = 8192,  # Maximum output token length
        batch_size=48, # Maximum concurrency for inference
        trust_remote_code=False,
        generation_kwargs = dict(
            temperature = 0,
            seed = 1234,
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
```

### 5.4 Starting the Inference Server on Multiple Machines

Refer to the [vllm_ascend GLM5 guide](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/GLM5.md) to launch the dual-node A3 inference service. Keep `host_port` consistent with the configuration in the previous section, and set `max_model_len` to the sum of `data.max_prompt_length` and `data.max_response_length` during training.

### 5.5 Start the vLLM evaluation task

Run the following command to start the online inference evaluation task. This command calls the deployed vLLM inference backend and loads the corresponding model configuration to complete the automated evaluation:

```
ais_bench --models vllm_api_stream_chat --datasets aime2025_gen_0_shot_chat_prompt
```

After training the model, the core capability metrics show stable improvement. The evaluation scores on the AIME2025 mathematical reasoning dataset rise steadily, and the model also achieves continuous score gains on the GPQA graduate-level professional science dataset. There are no knowledge degradation or catastrophic forgetting issues, and the training optimization results meet expectations.

| Evaluation Dataset | GLM5-base | 10step | 15step | 40step | 50step |
| ---------- | --------- | ------ | ------ | ------ | ------ |
| aime2025   | 47.5      | 49.17  | 49.17  | 48.33  | 52.5   |
| gpqa       | 64.65     | 68.81  | 68.43  | 69.07  | 71.21  |

## 6. Summary

This document fully covers the end-to-end practice of migrating large models from GPUs to Ascend NPUs or independently adapting them on NPUs. The process is mainly divided into five key stages: environment setup, component integration, precision alignment, performance optimization, and evaluation and verification. This guide provides developers with actionable and reusable operation guides and problem solutions.

In the early preparation phase, focus on controlling environment dependency versions, model weight precision, and dataset formats to lay the foundation for subsequent adaptation. During component integration, follow the principle of verifying single components first before integrating the entire network. Prioritize ensuring the stable adaptation of the inference engine, training engine, and weight conversion tools, and complete customized modifications for special model structures. Precision alignment is the core of migration adaptation. Closely monitor training and inference consistency metrics, and resolve common differences such as framework implementation and precision types through module-by-module troubleshooting. For MoE models, enable the Routing Replay mechanism to ensure training stability. Performance optimization must follow a standardized process, focusing on the core inference and training phases. Improve efficiency and reduce resource consumption through graph mode, operator fusion, and other methods. Finally, verify through standardized evaluation to ensure that the model's business performance meets the standard after migration, without knowledge degradation.

Overall, following this process effectively reduces NPU migration and adaptation costs. You can avoid common pitfalls and run large models stably and efficiently on Ascend NPUs.
