Profiling Collection Guide
==================================================================================

Last updated: 07/13/2026.

This is a tutorial for data collection on Ascend devices using the GRPO or DAPO algorithm with the FSDP or MindSpeed (Megatron) backend.

Configuration
-------------

Use a two-level profile setting to control data collection.

- Global collection control: Use the configuration items in verl/trainer/config/ppo_trainer.yaml(FSDP) or verl/trainer/config/ppo_megatron_trainer.yaml(MindSpeed) to control the collection mode and number of steps.
- Role profile control: Control collection and other parameters using the configuration items in each role.

Global Collection Control
~~~~~~~~~~~~~~~~~~~~~~~~~

-  global_profiler: Sets the collection tool, training steps, and result save path. The rank for Ascend performance collection is controlled by each role's ``profiler.all_ranks`` and ``profiler.ranks``.

   -  tool: The name of the collection tool (string). The default value is ``null``. To collect Ascend performance data, set ``tool: npu`` under ``global_profiler`` in the YAML file, or specify ``global_profiler.tool=npu`` on the command line.

      -  nsys: NVIDIA's official system-level profiling tool.
      -  npu: The native profiling tool for Huawei Ascend chips.
      -  torch: The built-in profiler in the PyTorch framework.
      -  torch_memory: The device memory trace analyzer for PyTorch (based on the device memory history snapshot feature).
      -  precision_debugger: Performs precision debugging using msprobe.

   -  steps: Set this parameter to a list containing the steps to collect, for example [2, 4], to collect step 2 and step 4. If you set it to null, no collection is performed.
   -  save_path: Specify the path to save the collected data. The default value is "outputs/profile".

Role Profiler Control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the ``profiler`` field of each role, you can control the collection mode for that role.

-  enable: Whether to enable performance profiling for this role.
-  all_ranks: Whether to collect data from all ranks.
-  ranks: The list of ranks to collect data from. If it is empty, no data is collected.
-  tool_config: The configuration for the profiling tool used by this role.

Control the specific collection behavior using the parameters in each role's ``profiler.tool_config.npu``:

-  level: Collection level -- options include level_none, level0, level1, and level2

   -  level_none: Disables all level-based data collection (turns off profiler_level).
   -  level0: Collects high-level application data, underlying NPU data, and operator execution details on the NPU. Balancing data volume and analysis capabilities, level0 is the recommended default configuration.
   -  level1: Adds AscendCL data at the CANN layer and AI Core performance metrics on the NPU to level0.
   -  level2: Adds Runtime data at the CANN layer and AI CPU metrics to level1.

-  contents: A list of options that control the collected content, for example,
   npu, cpu, memory, shapes, module, and stack.

   -  npu: Whether to collect device-side performance data.
   -  cpu: Whether to collect host-side performance data.
   -  memory: Whether to enable memory analysis.
   -  shapes: Whether to record tensor shapes.
   -  module: Whether to record framework-level Python call stack information. Compared with stack, using module to record call stack information is recommended because it causes lower performance overhead.
   -  stack: Whether to record operator call stack information.

-  analysis: Whether to enable automatic data parsing.
-  discrete: Whether to use discrete mode.
-  schedule: Configures the collection window. After verl completes each Actor/Critic update mini-batch,
   it calls ``profiler.step()`` once to advance the schedule. This takes effect only when ``active > 0``:

   -  skip_first: The number of initial mini-batches to ignore before the first cycle starts.
   -  wait: The number of idle (not collected) mini-batches at the beginning of each cycle.
   -  warmup: The number of mini-batches that are traced but discarded in each cycle, used to let the profiler stabilize.
   -  active: The number of mini-batches actually recorded in each cycle. Set to ``0`` (default) to disable scheduling; negative values are not supported.
   -  repeat: The number of recording cycles. ``0`` (default) indicates continuous repetition until profiling ends.

   When ``discrete=False``, the profiler with a schedule starts before calculating log-prob.
   Therefore, the schedule affects all stages covered by the profiler, not just the update mini-batch.
   For example, if you set ``wait=1``, the initial log-prob calculation occurs during the wait phase, and its trace is not recorded.
   The initial ``skip_first`` or ``warmup`` phase may also prevent data from preceding stages from being retained.
   When ``discrete=True``, only the Actor update uses the schedule, and the log-prob phase collects data in full.

   For the Critic, the schedule is only supported when ``discrete=False``. When ``discrete=True``,
   each Critic mini-batch is fully collected, and the schedule does not take effect even if ``active > 0``.

-  profile_token_start: Only effective under the rollout role. It specifies the starting response token for collection during the rollout decoding phase. This parameter takes effect when it is valid (starting from 0, satisfying ``profile_token_end > profile_token_start``, and the interval is within the response length).
-  profile_token_end: Only effective under the rollout role. It specifies the ending response token for collection during the rollout decoding phase (the right boundary is exclusive). This parameter takes effect when it is valid (starting from 0, satisfying ``profile_token_end > profile_token_start``, and the interval is within the response length).

Example
-------

Disable collection
~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

   global_profiler:
     steps: null # disable profile

End-to-end profiling
~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         tool: npu
         steps: [1, 2, 5]
         save_path: ./outputs/profile
      actor_rollout_ref:
         actor:  # Set the profiler collection configuration parameters for the actor role
            profiler:
               enable: True
               all_ranks: True
               tool_config:
                  npu:
                     discrete: True
                     contents: [npu, cpu]  # Controls the collection list. The default is cpu and npu. You can configure memory, shapes, module, and so on.

Separation of training and inference phases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         tool: npu
         steps: [1, 2, 5]
         save_path: ./outputs/profile
      actor_rollout_ref:
         actor:
            profiler:
               enable: True  # Set to True to collect training phase data
               all_ranks: False
               ranks: [0]  # Global Rank 0
               tool_config:
                  npu:
                     discrete: True
                     contents: [npu, cpu]
                     # Optional: sample by mini-batch schedule; if not set, collect all mini-batches of the actor
                     schedule:
                        skip_first: 0
                        wait: 0
                        warmup: 1  # Warm up for one mini-batch
                        active: 1  # Collect the second mini-batch
                        repeat: 1  # Stop after collecting one cycle
         rollout:
            profiler:
               enable: True  # Set to True to collect inference phase data
               all_ranks: False
               ranks: [0]  # Global NPU rank; mapped to the inference instance (replica) that owns this rank
               tool_config:
                  npu:
                     discrete: True  # In Agent Loop mode, discrete mode must be enabled
                     # Optional: collect lightweight inference data by response token interval; if start/stop is not set, collect the entire rollout phase
                     profile_token_start: 30
                     profile_token_end: 60
         # ref follow actor settings

Quick Start
-----------

Disable collection
~~~~~~~~~~~~~~~~~~~~

.. code:: bash

            global_profiler.steps=null

End-to-end profiling
~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

        global_profiler.tool=npu
        global_profiler.steps="[1, 2, 5]" # Steps to collect
        global_profiler.save_path=./outputs/profile
        actor_rollout_ref.actor.profiler.enable=True
        actor_rollout_ref.actor.profiler.all_ranks=False
        actor_rollout_ref.actor.profiler.ranks="[0]" # Collect only rank0
        actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True # Discrete mode is recommended. Data of each stage is stored separately.
        actor_rollout_ref.actor.profiler.tool_config.npu.contents="['npu','cpu']" # Controls the collection list. The default is cpu and npu. You can configure memory, shapes, module, and so on.
        actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
        actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False # Disables automatic data parsing.
        # rollout & ref follow actor settings


Lightweight Inference Data Collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

      global_profiler.tool=npu
      global_profiler.steps="[1, 2, 5]" # Steps to collect
      global_profiler.save_path=./outputs/profile
      actor_rollout_ref.actor.profiler.enable=True
      actor_rollout_ref.actor.profiler.all_ranks=False
      actor_rollout_ref.actor.profiler.ranks="[0]" # Only collect rank0
      actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True # Discrete mode is recommended. Data of each stage is stored separately.
      actor_rollout_ref.actor.profiler.tool_config.npu.contents="['npu','cpu']" # Controls the collection list. Defaults to cpu and npu, and can be configured to memory, shapes, module, and so on.
      actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
      actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False # Disable automatic data parsing
      # Optional: sample by mini-batch schedule. If not set, all mini-batches of the actor are collected.
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.skip_first=0
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.wait=0
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.warmup=1  # Warm up one mini-batch
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.active=1  # Collect the second mini-batch
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.repeat=1  # Stop after collecting one cycle

      actor_rollout_ref.rollout.profiler.enable=True
      actor_rollout_ref.rollout.profiler.all_ranks=False
      actor_rollout_ref.rollout.profiler.ranks="[0]" # Only collect rank 0
      # Optional: collect inference data in a lightweight manner by response token range; if start/stop are not set, the entire rollout phase is collected
      actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_start=30
      actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_end=60
      # ref follow actor settings

**Agent Loop Mode Description**:

In `Agent Loop <https://verl.readthedocs.io/en/latest/advance/agent_loop.html>`_ mode, you **must use discrete mode** to collect performance data for the Rollout phase. In this case, the inference engine backend triggers the Profiler.

1. Rank definition: The ranks in the rollout configuration are global NPU ranks, which are consistent with the training role. Each rollout instance (replica) spans ``world_size = tensor_model_parallel_size * data_parallel_size * pipeline_model_parallel_size`` NPUs. Each specified rank is mapped to the instance that owns it ( ``replica = rank // world_size``), and the entire instance is profiled. For example, when ``tp=8``, ``ranks: [0, 8]`` profiles the instances that hold global rank 0 and 8 (that is, replica 0 and replica 1).

2. Inference engine support: The vLLM and SGLang engines are currently supported, and no additional setup is required. The details are as follows:

   - vLLM engine: Automatically collects performance data of the AsyncLLM scheduling stack and the inference process. Setting analysis (not parsed by default; requires offline parsing) and profiler_level (level1 by default) is not supported.
   - SGLang engine: Automatically collects performance data of the inference process. The memory configuration item in contents is not supported. Setting analysis (parsed by default) and profiler_level (level0 by default) is not supported.

**Fully Async Policy mode description**:

1. In `Fully Async Policy <https://verl.readthedocs.io/en/latest/advance/fully_async.html>`_ mode, `global_profiler.steps` represents the `step` after each `update_weights` round. This is consistent with synchronous mode, rather than the `mini-batch step` of a single round.

2. Because the AgentLoop collection capability is reused, the precautions in `Fully Async Policy <https://verl.readthedocs.io/en/latest/advance/fully_async.html>`_ mode are the same as those for AgentLoop.

Visualization
-------------

The collected data is stored in the save_path directory set by the user. You can visualize the data using the `MindStudio Insight <https://www.hiascend.com/document/detail/zh/mindstudio/latest/GUI_baseddevelopmenttool/MindStudioInsight/docs/zh/install_guide/mindstudio_insight_install_guide.md>`_ tool.

Additionally, in Linux environments, the MindStudio Insight tool provides a `JupyterLab plugin <https://www.hiascend.com/document/detail/zh/mindstudio/latest/GUI_baseddevelopmenttool/MindStudioInsight/docs/zh/install_guide/mindstudio_insight_install_guide.md>`_ form, offering a more intuitive and interactive operation interface. The advantages of the JupyterLab plugin are as follows:

- Seamless integration: You can run the MindStudio Insight tool directly in a Jupyter environment without switching platforms or copying server data, enabling immediate data use after collection.
- Quick start: You can quickly start the MindStudio Insight tool through the JupyterLab command line or graphical user interface.
- Smooth operation: In a Linux environment, starting MindStudio Insight through JupyterLab resolves performance stuttering compared to full-package communication, significantly improving the user experience.
- Remote access: You can start MindStudio Insight remotely and connect through a local browser for direct visual analysis. This alleviates the difficulty of uploading and downloading large model training or inference data.

If the analysis parameter is set to False, perform offline parsing after collection:

.. code:: python

    import torch_npu
    # Set profiler_path to the parent directory of the "localhost.localdomain_<PID>_<timestamp>_ascend_pt" directory
    torch_npu.profiler.profiler.analyse(profiler_path=profiler_path)


Advanced Guide: Fine-grained Collection
---------------------------------------

Background and Challenges
~~~~~~~~~~~~~~~~~~~~~~~~~~

Although the configuration-file-based collection method described above is convenient, it faces challenges in **Long Context** or **Large Global Batch Size** training scenarios.
Within a complete training step, model computation exhibits high-frequency, repetitive characteristics:

1. Rollout phase: Sequence generation (Generate Sequence) is an autoregressive process that involves thousands of forward computations of the Decoder model.
2. Training phase: To control peak device memory, verl typically splits the training data into multiple micro-batches and processes them sequentially.

   - compute_log_prob (Actor/Ref): This step involves multiple rounds of forward-only propagation.
   - update_policy (Actor/Critic): This step involves multiple rounds of forward and backward propagation.

This behavior causes full profiling to generate a massive number of duplicate operator records. The following figure shows this:

.. image:: https://raw.githubusercontent.com/mengchengTang/verl-data/master/verl_ascend_profiler.png
   :alt: Diagram of full profiling generating a large number of duplicate operator records

Even if you use the ``discrete`` mode, the performance data file for a single stage can still reach several TB, causing **parsing failures** or **visualization tool lag**.

Solution: Critical Path Sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To resolve the preceding issues, you can adopt the **critical path sampling** strategy: using the APIs provided by `torch_npu.profiler <https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/torch_npu-profiler/torch_npu-profiler-profile.md>`_, directly modify the Python source code to collect only representative data segments (such as a specific Decode Step or the first micro-batch).

    **Important**

    1. This section involves directly modifying the source code. Back up the files before modification, and restore them after debugging is complete.
    2. When you use code instrumentation for data collection, make sure to **disable global profiling** (``global_profiler: steps: null``) in ``ppo_trainer.yaml`` or ``ppo_megatron_trainer.yaml`` to avoid Profiler conflicts.

1. Add a script to control collection granularity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

    export PROFILE_STEP=2 # Collect specified steps
    export ROLLOUT_PROFILE=true
    export UPDATE_PROFILE=true
    export WITH_MODULES=false # Collect Python call stacks
    export WITH_STACK=false # Collect operator call stacks
    export WITH_MEMORY=false # Collect memory
    export WITH_SHAPE=true # Collect tensor shapes
    export PROFILE_RANKS=0 # Collect rank0
    export UPDATE_PROFILE_PATH="./outputs/update_profile"
    export ROLLOUT_PROFILE_PATH="./outputs/rollout_profile"

2. Fine-grained Collection in the Rollout Phase
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the vLLM or SGLang inference engine, you can control the `` schedule `` parameter to collect model forward propagation performance data at a specific token.

**vLLM engine**

- **Reference versions**: vLLM v0.18.0, vLLM-Ascend v0.18.1
- **Modified file**: ``vllm-ascend/vllm_ascend/worker/worker.py``

.. code-block:: diff

      class NPUWorker(WorkerBase):

          def __init__(self, *args, **kwargs):
              # ... existing code ...

  +           # Profile collection
  +           import os
  +           self.profiler_npu = None
  +           if os.environ.get('ROLLOUT_PROFILE', "false") == "true":
  +               # Initialize profiler
  +               import torch_npu
  +               experimental_config = torch_npu.profiler._ExperimentalConfig(
  +                   profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
  +               )
  +               self.profiler_npu = torch_npu.profiler.profile(
  +                   activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
  +                   with_modules=os.environ.get('WITH_MODULES', "false") == "true",
  +                   profile_memory=os.environ.get('WITH_MEMORY', "false") == "true",
  +                   record_shapes=os.environ.get('WITH_SHAPE', "false") == "true",
  +                   with_stack=os.environ.get('WITH_STACK', "false") == "true",
  +                   experimental_config=experimental_config,
  +                   # Skip the first 29 steps, warm up for 1 step, collect 30 steps, and repeat 1 time.
  +                   schedule=torch_npu.profiler.schedule(wait=29, warmup=1, active=30, repeat=1),
  +                   on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('ROLLOUT_PROFILE_PATH'), analyse_flag=True)  # Save path for collected data, whether to parse online
  +               )
  +               self.profiler_npu.start()

              # ... existing code ...

          def execute_model(self, scheduler_output=None, intermediate_tensors=None, **kwargs):
              # ... existing code ...
              output = self.model_runner.execute_model(scheduler_output,
                                                  intermediate_tensors)

  +           if self.profiler_npu is not None:
  +               self.profiler_npu.step()  # Drives the schedule to collect data for some decode steps

              # ... existing code ...

**SGLang engine**

- **Reference version**: SGLang master branch
- **Modified file**: ``sglang/python/sglang/srt/model_executor/model_runner.py``

.. code-block:: diff

      class ModelRunner:

          def __init__(self, *args, **kwargs):
              # ... existing init code ...

  +           # Profile collection
  +           import os
  +           self.profiler_npu = None
  +           if os.environ.get('ROLLOUT_PROFILE', "false") == "true":
  +               # Initialize profiler
  +               import torch_npu
  +               experimental_config = torch_npu.profiler._ExperimentalConfig(
  +                   profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
  +               )
  +               self.profiler_npu = torch_npu.profiler.profile(
  +                   activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
  +                   with_modules=os.environ.get('WITH_MODULES', "false") == "true",
  +                   profile_memory=os.environ.get('WITH_MEMORY', "false") == "true",
  +                   record_shapes=os.environ.get('WITH_SHAPE', "false") == "true",
  +                   with_stack=os.environ.get('WITH_STACK', "false") == "true",
  +                   experimental_config=experimental_config,
  +                   # Skip the first 29 steps, warm up for 1 step, collect 30 steps, and repeat 1 time.
  +                   schedule=torch_npu.profiler.schedule(wait=29, warmup=1, active=30, repeat=1),
  +                   on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('ROLLOUT_PROFILE_PATH'), analyse_flag=True)  # Save path for collected data, whether to parse online
  +               )
  +               self.profiler_npu.start()

          def forward(self, forward_batch, **kwargs):
              # ... existing code ...

  +           if self.profiler_npu is not None:
  +               self.profiler_npu.step()  # Drives the schedule to collect data for some decode steps

              return output

3. Fine-grained collection in the update_policy (Actor & Critic) phase
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Update phase includes forward and backward propagation. Under the unified model engine, ``TrainingWorker.train_mini_batch`` in ``verl/workers/engine_workers.py`` drives the mini-batch loop and calls ``train_batch`` for each mini-batch.

**FSDP backend**

The FSDP backend supports collecting data at the mini-batch and micro-batch granularity.
For the mini-batch level, instrument ``TrainingWorker.train_mini_batch``;
for the micro-batch level, instrument the micro-batch loop in
``forward_backward_batch`` of the FSDP engine.

- **Modified file**: ``verl/workers/engine_workers.py``
  (``TrainingWorker.train_mini_batch``, mini-batch granularity) or
  ``verl/workers/engine/fsdp/transformer_impl.py``
  (``FSDPEngineWithLMHead.forward_backward_batch``, micro-batch granularity)

.. code-block:: diff

      class TrainingWorker(Worker, DistProfilerExtension):

          def __init__(self, config: TrainingWorkerConfig):
              # ...
  +           self.step = 1

          def train_mini_batch(self, data: TensorDict) -> TensorDict:
             # ...

  +          import os
  +          import torch_npu
  +          if self.step == int(os.environ.get('PROFILE_STEP', 1)) and os.environ.get('UPDATE_PROFILE', "false") == "true":
  +              # Prepare the profiler
  +              experimental_config = torch_npu.profiler._ExperimentalConfig(
  +                  profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
  +              )
  +              self.prof_npu = torch_npu.profiler.profile(
  +                  activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
  +                  with_modules=os.environ.get('WITH_MODULES', "false") == "true",
  +                  profile_memory=os.environ.get('WITH_MEMORY', "false") == "true",
  +                  record_shapes=os.environ.get('WITH_SHAPE', "false") == "true",
  +                  with_stack=os.environ.get('WITH_STACK', "false") == "true",
  +                  experimental_config=experimental_config,
  +                  # Collect data for only the first mini-batch (including the computation of all micro-batches and one optimizer update)
  +                  schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
  +                  on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('UPDATE_PROFILE_PATH'), analyse_flag=True)
  +              )
  +              if str(torch.distributed.get_rank()) in os.environ.get('PROFILE_RANKS', "0").split(','):
  +                  self.prof_npu.start()

             for batch_idx, mini_batch_td in enumerate(dataloader):
                 # ... Internally calls self.train_batch(mini_batch_td), which inside the engine
                 # performs Forward & Backward for each micro-batch, and completes one optimizer update ...
                 actor_output = self.train_batch(mini_batch_td)

  +              if self.step == int(os.environ.get('PROFILE_STEP', 1)) and os.environ.get('UPDATE_PROFILE', "false") == "true":
  +                  # Drive the schedule and collect for the mini-batch. To collect for the micro-batch, move self.prof_npu.step() into the micro-batch loop.
  +                  if str(torch.distributed.get_rank()) in os.environ.get('PROFILE_RANKS', "0").split(','):
  +                      self.prof_npu.step()
  +          # End of this mini-batch
  +          self.step += 1


**Megatron backend**

The Megatron backend supports collection at the mini-batch granularity, and the entry point is also
``TrainingWorker.train_mini_batch``: The Megatron engine internally calls Megatron's
pipeline parallel forward/backward scheduling and executes an optimizer step.

- **File to modify**: ``verl/workers/engine_workers.py``
  (``TrainingWorker.train_mini_batch``) — This is identical to the FSDP code snippet above.
  Change the output directory name (for example, ``./outputs/megatron_actor_update_profile``)
  to distinguish the traces of different backends.

4. Fine-grained collection for the compute_log_prob (Actor & Ref) phase
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This stage calculates the probability distributions of the new and old policies. Under the unified model engine, log-prob calculations for both the actor and the reference model go through ``TrainingWorker.infer_batch`` and are ultimately dispatched to the corresponding backend engine's ``BaseEngine.infer_batch``.

**FSDP backend**

The FSDP backend allows fine-grained control at the micro-batch level. You can insert instrumentation within the micro-batch loop during the forward process of the FSDP engine.

- **Modified file**: ``verl/workers/engine/fsdp/transformer_impl.py``
  (``FSDPEngineWithLMHead.forward_backward_batch`` / ``forward_step``)

.. code-block:: diff

      # ... import dependencies ...
  +   import torch_npu

      class FSDPEngineWithLMHead(FSDPEngine):

          def forward_backward_batch(self, data: TensorDict, loss_function, forward_only=False):

  +           role = "Ref" if forward_only and not self.optimizer_config else "Actor"
  +           # Prepare the profiler (same configuration as above, omitted)
  +           experimental_config = torch_npu.profiler._ExperimentalConfig(...)
  +           self.prof_npu = torch_npu.profiler.profile(
  +               # ...  (same configuration as above, omitted)
  +               # wait=0, warmup=0, active=1: directly collect the first micro-batch
  +               schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
  +               on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(f"./outputs/{role}_compute_log_prob", analyse_flag=True)
  +           )

  +           # forward_backward_batch is shared by ref and actor, distinguished by the role flag;
  +           # If you need to collect actor_compute_log_prob, change it to role == "Actor":
  +           if role == "Ref":
  +               self.prof_npu.start()

              for micro_batch in micro_batches:

                  # ... original computation logic ...
                  with torch.no_grad():
                      output = self.forward_step(micro_batch, loss_function, forward_only=True)

  +                   # Drive the schedule to collect micro-batches
  +                   if role == "Ref":
  +                       self.prof_npu.step()

                  # ...


**Megatron backend**

The Megatron backend manages micro-batch scheduling internally through the Megatron pipeline parallelism ``forward_backward_func``. It currently does not support fine-grained collection at the micro-batch level through simple code instrumentation. Use the global profiler configuration for collection.
