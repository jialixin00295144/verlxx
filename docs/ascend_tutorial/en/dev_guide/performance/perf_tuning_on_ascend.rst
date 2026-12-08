Ascend Performance Tuning Guide
====================================

Last updated: 01/29/2026.

Author: `Xiaobo Hu <https://github.com/tardis-key>`_, `Haozhe Li <https://github.com/ZLiao097>`_

The performance tuning methods described in `Perf Tuning <https://github.com/verl-project/verl/blob/main/docs/perf/perf_tuning.rst>`_ also apply to Ascend devices. This document highlights Ascend-specific tuning techniques, including fused operator optimization, specific hardware configurations, and Ascend affinity features.

Fused Operators
--------------------------

Common Fused Operators List
**********************************

The optimization principle of fused operators is to use mathematically equivalent substitutions to fuse multiple operators into a single operator's computation. This reduces redundant computation and the number of dispatches, thereby improving performance. Several typical NPU fused operators are listed below. All of them have been replaced in npu_patch.py for the Qwen2 and Qwen3 series models.

For all fused operators currently used in verl, refer to `npu_patch.py <https://github.com/verl-project/verl/blob/main/verl/workers/engine/fsdp/models/npu_patch.py>`_

Matrix Computation-Communication operator fusion (MC2) 
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
MC2 is a general term for a series of computation-communication fusion operators in CANN. These operators fuse originally serial communication and computation operations, optimizing performance through internal splitting and pipeline parallel execution.

In vllm-ascend, you can specify the following environment variables:

.. code-block:: sh

    export VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE=1

Enable ``torch_npu.npu_mm_all_reduce_base`` in the forward ``RowParallelLinear`` to merge the separate ``matmul`` and ``allreduce`` into a single fused operator.

`RotaryMul&RotaryMulGrad <https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/torch_npu/torch_npu-npu_rotary_mul.md>`_
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

torch_npu API: ``torch_npu.npu_rotary_mul(x, r1, r2)``

Parameter description:

- x: A required four-dimensional Tensor that passes in q or k. Common shapes are ``[B, N, S, D]``, ``[B, S, N, D]``, or ``[S, B, N, D]``.

- r1: A required 4D Tensor representing cosine values. Common shapes are ``[1, 1, S, D]``, ``[1, S, 1, D]``, or ``[S, 1, 1, D]``.

- r2: A required four-dimensional Tensor that represents sine values. Common shapes are ``[1, 1, S, D]``, ``[1, S, 1, D]``, or ``[S, 1, 1, D]``.

`RmsNorm&RmsNormGrad <https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/torch_npu/%EF%BC%88beta%EF%BC%89torch_npu-npu_rms_norm.md>`_
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

torch_npu API: ``torch_npu.npu_rms_norm(self, gamma, epsilon=1e-06) -> (Tensor, Tensor)`` 
Parameter description:

- self: Tensor type, and the shape supports 1 to 8 dimensions.

- gamma: Tensor type, usually a weight. The shape must match the last few dimensions of self.

- epsilon: A Float data type used to prevent division by zero errors.

Output description:

- The first output is a Tensor, which is the final output y of the calculation formula.

- The second output is a Tensor, the intermediate result rstd of rms_norm, used for backward computation.

`SwiGLU <https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/torch_npu/%EF%BC%88beta%EF%BC%89torch_npu-npu_swiglu.md>`_
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

torch_npu API: ``torch_npu.npu_swiglu(Tensor self, int dim=-1) -> (Tensor)``

Parameter description:

- self: Tensor type, and the shape supports 1 to 8 dimensions.

- dim: Int type, defaults to -1.

Output description:

- The output is a Tensor, which is the final output y of the calculation formula.

`GroupMatMul <https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md>`_
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Function prototype:

.. code:: python

    npu_grouped_matmul(
        x, 
        weight, 
        *, 
        bias=None, 
        scale=None, 
        offset=None, 
        antiquant_scale=None, 
        antiquant_offset=None, 
        per_token_scale=None, 
        group_list=None, 
        activation_input=None, 
        activation_quant_scale=None, 
        activation_quant_offset=None, 
        split_item=0, group_type=None, 
        group_list_type=0, 
        act_type=0, 
        output_dtype=None, 
        tuning_config=None
    ) -> List[Tensor]

For detailed usage, refer to the document link in the title.

Using FSDP backend fused operators
**********************************

In the ``verl/workers/engine/fsdp/models/npu_patch.py`` file, the available fused operators are replaced using patches. You can use them by default without performing any other operations.

Using fused operators in the Megatron backend
*********************************************

The fused operators of Megatron are integrated in MindSpeed. Add specific parameters to enable them:

1. **Flash Attention (must be enabled)**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True

2. **RotaryMul**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=True
       +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb=True

3. **RMSNorm**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rmsnorm=True

4. **GroupMatMul**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True

5. **SwiGLU**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=True

6. **Permute/Unpermute**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.fused_permute_unpermute=True

7. **MC2**
   ::

       +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_mc2=True

Ascend general configuration
----------------------------

`Operator dispatch <https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/ENV/docs/zh/environment_variable_reference/TASK_QUEUE_ENABLE.md>`_
************************************************************************************************************************************************************************************************************

You can configure the optimization level of the task_queue operator dispatch queue through `TASK_QUEUE_ENABLE`. The default is Level 1 optimization. This configuration reduces the host dispatch time and can alleviate the issue of an excessively large overall free time caused by dispatching.

.. image :: https://github.com/verl-project/verl-data/blob/main/images/ascend/perf_tuning_task_queue.png
    :alt: Task queue pipeline diagram for different dispatch optimization levels of TASK_QUEUE_ENABLE, showing how first-level and second-level pipelines overlap dispatch latency
    :width: 500px

Level 0 : Does not enable dispatch pipeline optimization.

Level 1 : Divides the operator dispatch task into two stages. It places part of the tasks (mainly aclnn operator calls) on the newly added second-level pipeline. The first- and second-level pipelines pass tasks through an operator queue and run in parallel. This reduces the overall dispatch time by partially overlapping execution, improving end-to-end performance.

Level 2 : Building upon the Level 1 optimization, this further balances the task load between the first-level and second-level pipelines. It mainly migrates workspace-related tasks to the second-level pipeline, achieving better masking effects and greater performance gains. This configuration only takes effect in binary scenarios. The recommended configuration value is Level 2 optimization.

`Communication Algorithm Orchestration Expansion <https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/envvar/envref_07_0096.html>`_
************************************************************************************************************************************************************************************************************
Use the environment variable ``HCCL_OP_EXPANSION_MODE=AIV`` to configure the orchestration expansion location of the communication algorithm. The following values are supported:

- **AI_CPU:** Indicates that the orchestration and expansion location of the communication algorithm is on the AI CPU on the Device side. The Device side automatically selects the corresponding scheduler based on the hardware model.

- **AIV:** Indicates that the communication algorithm is orchestrated and expanded on the Device-side Vector Core, and execution is also on the Vector Core.

- **HOST:** Indicates that the orchestration and expansion location of the communication algorithm is the Host-side CPU. The Device side automatically selects the corresponding scheduler based on the hardware model.

- **HOST_TS:** Indicates that the orchestration and expansion location of the communication algorithm is on the Host-side CPU. The Host dispatches tasks to the Task Scheduler on the Device, and the Task Scheduler on the Device performs task scheduling and execution.

Inference phase tuning
--------------------------

Chunked Prefill in V1
***************************

The current version of vLLM enables vLLM V1 by default. Use the following configuration to enable Chunked Prefill:

.. code-block:: sh

    actor_rollout_ref.rollout.enable_chunked_prefill=True

For the principles, refer to `the official VLLM documentation <https://docs.vllm.ai/en/v0.4.2/models/performance.html>`_.

Graph Mode
***************************

Similar to CUDA, the NPU enables **ACL Graph** through the following configurations:

.. code-block:: sh

    actor_rollout_ref.rollout.enforce_eager=False

.. note::
    ACL Graph and ``taskqueue Level 2`` conflict in principle, and **they cannot be enabled at the same time**.

Training phase tuning
--------------------------

FSDP
**********************************

.. csv-table::
   :header: "FSDP", "Description"
   :widths: 30, 60

   "/","Only shards the optimizer (ZeRO-1)"
   SHARD_GRAD_OP,Shards gradients and the optimizer (ZeRO-2)
   "HYBRID_SHARD","Shards weights, gradients, and the optimizer (ZeRO-3)"
   "2D device_mesh+HYBRID_SHARD","Also known as HSDP (FSDP+DDP). For example, if device_mesh=[2,8], every 8 ranks form an FSDP group. FSDP sharding is performed within the group. There are two groups in total, and DDP is performed between the two groups. Gradients are synchronized through allreduce."
   "2D device_mesh+HYBRID_SHARD_ZERO2","The Zero2 version of HSDP"
   NO_SHARD,DDP

FSDP does not support ZeRO-1. verl determines the device mesh value based on the number of devices and ``actor_rollout_ref.actor.fsdp_config.fsdp_size``, and uses ZeRO-3 for sharding by default. If the model is small (less than 7B is recommended), you can set the parameter ``actor_rollout_ref.actor.fsdp_config.reshard_after_forward`` to ``True``. This uses ZeRO-2 on FSDP/FSDP2 to optimize performance.

Megatron
**********************************

For larger models, using Megatron as the training backend allows for more flexible performance tuning.

When DP parallelism cannot fit the model in device memory, enable TP first to split the model weights. If the model is still too large, enable PP for further splitting. If the sequence is too long and causes excessive activations, enable CP and SP for optimization. For MoE models, additionally enable EP to control expert splitting. If the experts are too small, to avoid splitting the weights too finely, enable ETP to avoid TP splitting in the MoE part. Instead, distribute multiple complete experts across DP and TP.

TP, PP, EP, ETP, and Megatron are used in the same way. The method to enable CP and SP on the NPU is as follows:

- SP: ``Sequence Parallel`` builds upon Tensor Parallel to further improve computational efficiency. It is a parallel computing method that splits the sequence dimension of input data. On the NPU, you can call SP using MindSpeed:
  ::

      actor_rollout_ref.actor.megatron.override_transformer_config.sequence_parallel=True

- CP: ``Context Parallel`` is a method that processes neural network activations in parallel across multiple GPUs/NPUs by partitioning the input tensor along the sequence dimension. On NPUs, you invoke CP through MindSpeed (both parameters must be added simultaneously):
  ::

      actor_rollout_ref.actor.megatron.context_parallel_size
      actor_rollout_ref.actor.megatron.override_transformer_config.context_parallel_size

Megatron-distributed optimizer
**********************************

When dealing with larger models, you usually need to shard the optimizer to each card in a DP domain to save device memory. To enable the distributed optimizer on the NPU using the Megatron backend:

::

    +actor_rollout_ref.actor.megatron.override_transformer_config.use_distributed_optimizer=True
