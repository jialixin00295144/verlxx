Ascend Quick Start Guide
========================

**Last updated:** 2026/11/12.

.. contents:: Contents
   :local:
   :depth: 2

Key updates
-----------

- 2026/06/30: Added coverage for four common training and inference backend combinations to help you quickly select an appropriate startup script during the quickstart phase.
- 2026/05/13: Separated the quick start and installation guidance.
- 2025/12/11: Existing verl scenarios currently support automatic identification of NPU device types. When you run GPU scripts on Ascend, you generally no longer need to explicitly set the ``trainer.device=npu`` parameter. You can still prioritize new features by setting ``trainer.device``, gradually adapting to the automatic identification capability.


Hardware support
----------------

- Atlas A2 training products
- Atlas A3 training products



Quick Start
---------------------------------

This guide targets the Ascend NPU environment. It provides a minimal GRPO training and verification process based on GSM8K and Qwen3-0.6B. It covers four training and inference backend combinations to help you get started quickly.

Verification scope:

- Environment entry: whether the verl entry is available;
- Data reading: whether the GSM8K dataset parses correctly;
- Component initialization: whether the actor, rollout, and reference worker can initialize;
- Model inference: whether the vLLM-Ascend/SGLang rollout can generate;
- End-to-end pipeline: whether the training process can complete the first step.

Configuration tips:

- Default configuration: The sample scripts use the Qwen3-0.6B model and the GSM8K dataset.
- Hardware adaptation: Because each A3 card has 2 dies, set the ``n_gpus_per_node`` parameter to 16 to run the samples (each A2 card has 1 die).

Environment Preparation
~~~~~~~~~~~~~~~~~~~~~~~

Before running the scripts in this guide, ensure that you have completed the verl Ascend environment installation. For environment installation details, refer to the `Ascend Installation Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/install_guidance.html>`_.

Prepare weights
~~~~~~~~~~~~~~~

1. Download the Qwen3-0.6B model weights from Hugging Face.

2. The default weight path in the script is ``~/models/Qwen/Qwen3-0.6B``. We recommend placing the weights under this path. If the path is different, modify MODEL_PATH in the script to point to the local path.

Data preparation
~~~~~~~~~~~~~~~~

1. Download the original GSM8K dataset from Hugging Face on your own.

2. Run the following command (adjust the command based on your actual dataset path).

   .. code-block:: bash

      python3 examples/data_preprocess/gsm8k.py --local_dataset_path /download/path/hf_data/gsm8k/

   Generates the following files:

      .. code-block:: text

         ~/data/gsm8k/train.parquet
         ~/data/gsm8k/test.parquet

Running method
~~~~~~~~~~~~~~~

1. Go to the project directory: ``cd /your/path/verl``.

2. Enable the CANN environment: Run the following command. (If you customized the CANN path, adjust the command based on the actual path.)

   .. code-block:: bash

      source /usr/local/Ascend/ascend-toolkit/set_env.sh
      source /usr/local/Ascend/nnal/atb/set_env.sh

3. Run the script: Four common training and inference backend combinations are currently provided. Refer to the following table to select the corresponding script:

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 60

   * - Combination
     - Training backend
     - Rollout backend
     - Running method
   * - vLLM + FSDP2
     - FSDP2
     - vLLM-Ascend
     - bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh
   * - vLLM + Megatron
     - Megatron
     - vLLM-Ascend
     - bash tests/special_npu/quick_start/run_qwen3_0_6b_megatron_vllm_ascend.sh
   * - SGLang + FSDP2
     - FSDP2
     - SGLang
     - bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_sglang_ascend.sh
   * - SGLang + Megatron
     - Megatron
     - SGLang
     - bash tests/special_npu/quick_start/run_qwen3_0_6b_megatron_sglang_ascend.sh

For detailed descriptions of the parameters in the script, see `Training Configuration Parameters and Metrics <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/dev_guide/model_dev/parameter_and_metrics.html>`_.

For starting multi-node tasks, refer to the `Multi-Machine Task Startup Practice Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/model_support/examples/multi-machine_task_startup_practice.html>`_.

More training examples
---------------------------------

For details about supported models, algorithms, training and inference backend combinations, and startup scripts, refer to
`NPU Model and Algorithm Support <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/model_support/model_and_algorithm_support.html>`_.

After completing the preceding quick verification, to explore more model and algorithm training examples in Ascend scenarios, visit the
`verl-ascend-recipe repository <https://github.com/verl-project/verl-ascend-recipe>`_.

Select the corresponding sample based on the target model and algorithm; follow the version requirements, environment configuration, and execution steps in the sample document.

Appendix
-------------------------------------------

Enabling the SGLang backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Currently, verl parses common inference parameters. For details, see the ``ServerArgs`` initialization parameters in `async_sglang_server.py <https://github.com/verl-project/verl/blob/main/verl/workers/rollout/sglang/async_sglang_server.py>`_.

You can pass other `SGLang parameters <https://github.com/sgl-project/sglang/blob/v0.5.10/docs/advanced_features/server_arguments.md>`_ using ``engine_kwargs``.


Converting vLLM backend scripts to SGLang
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you need to convert the vLLM backend inference script to SGLang yourself, add or modify the following parameters.

.. code-block:: bash

   # Required
   actor_rollout_ref.rollout.name=sglang \
   +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend="ascend" \

   # Optional
   # Enable inference EP. For detailed usage, see:
   # https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md
   ++actor_rollout_ref.rollout.engine_kwargs.sglang.deepep_mode="auto" \
   ++actor_rollout_ref.rollout.engine_kwargs.sglang.moe_a2a_backend="deepep" \

   # Must be set to True for MoE models with multiple DP (default is False)
   +actor_rollout_ref.rollout.engine_kwargs.sglang.enable_dp_attention=True \