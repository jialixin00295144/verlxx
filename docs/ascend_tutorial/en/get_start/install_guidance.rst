Ascend Installation Guide
=========================

Last updated: 11/13/2026.

.. contents:: Contents
   :local:
   :depth: 2

Key updates
-----------

-  2026/11/03: This branch adjusts the target versions of vLLM / vLLM-Ascend to ``0.30.0``,
   torch_npu to ``2.10.0.post7``, transformers to ``5.14.1``, xgrammar to ``>=0.2.1,<1.0.0``,
   triton-ascend to ``3.6.0.post2``, Megatron-LM to ``core_v0.18.0``, and MindSpeed remains ``core_r0.18.0``.
-  2026/08/29: Updated MindSpeed / Megatron-LM from ``core_r0.16.0`` to
   ``core_r0.18.0``. Deprecated mbridge and switched to Megatron-Bridge, with the Megatron-Bridge version being ``0.5.0``.
   Updated torch_npu to ``2.10.0.post4``.
-  2026/08/03: Updated vLLM / vLLM-Ascend from ``0.18.0`` to ``0.23.0``, and adjusted the
   corresponding basic environment versions of vLLM to torch ``2.10.0`` and torch_npu ``2.10.0.post2``.
-  2026/05/13: Following `PR
   #6291 <https://github.com/verl-project/verl/pull/6291>`__, updated vLLM /
   vLLM-Ascend from ``0.13.0`` to ``0.18.0``, and adjusted the
   corresponding basic environment versions of vLLM to torch ``2.9.0`` and torch_npu
   ``2.9.0.post2``.
-  2025/12/11: Existing verl scenarios currently support automatic identification of NPU device types. In principle, GPU
   scripts no longer need to explicitly set
   ``trainer.device=npu`` when running on Ascend; new features can still prioritize specifying the device type by setting ``trainer.device``.

..

   [Description] To automatically identify the NPU device type, the environment running the program must contain
   the ``torch_npu`` package. If the environment does not contain ``torch_npu``\ , you must still explicitly specify
   ``trainer.device=npu``\ .

Hardware support
----------------

Atlas A2 training products

Atlas A3 training products

..

   [Note] For software installation of Ascend 950PR&950DT products, refer to `Installation Guide (Ascend 950PR&950DT products) <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/install_guidance_950.html>`_.


Framework Backend Support
-------------------------

The current NPU supports the deployment of the following common training and inference backends. You can directly obtain the published images from our `Ascend image guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/dockerfile_build_guidance.html>`_, or perform a custom installation according to the following instructions.

.. list-table::
   :header-rows: 1

   * - Inference engine
     - Training engine
   * - vLLM
     - FSDP/FSDP2/Megatron
   * - SGLang
     - FSDP/FSDP2/Megatron

Deployment Guide
----------------

1. Obtaining, building, and using Docker images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We recommend using the existing image provided by `quay.io/ascend/verl <https://quay.io/repository/ascend/verl?tab=tags&tag=latest>`_ first to reduce environment configuration and dependency installation work.
If you need a custom environment, you can also build the image yourself based on the Dockerfile. For information about obtaining, building, and using the image, refer to
`Ascend Image Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/dockerfile_build_guidance.html>`_\ .


2. Custom installation - vLLM + FSDP/Megatron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

=============== ========================================== ===============================================================================================================================================================================
Dependencies    Version                                    Description                                                                                                                                                                    
=============== ========================================== ===============================================================================================================================================================================
HDK             ``26.2.rc1``                               NPU hardware driver and firmware                                                                                                                                               
CANN            ``9.2.1``                                  CANN software helps developers develop and run AI services on the Ascend software and hardware platform.                                                                       
Python          ``>=3.10, <3.13``\, recommended ``3.12``                                                                                                                                                                                  
torch           ``2.10.0``                                 PyTorch deep learning framework base package                                                                                                                                   
torch_npu       ``2.10.0.post7``                           NPU PyTorch Adapter Plugin                                                                                                                                                     
torchvision     ``0.25.0``                                 PyTorch image processing library                                                                                                                                               
torchaudio      ``2.10.0``                                 PyTorch audio processing library                                                                                                                                               
triton-ascend   ``3.6.0.post2``                            For NPU Triton adaptation, refer to the `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_vllm_mcore_npu.sh>`__ for installation commands.  
transformers    ``5.14.1``                                 The Hugging Face large model library provides model architectures and pre-trained weights.                                                                                     
xgrammar        ``>=0.2.1,<1.0.0``                         vLLM structured output dependency                                                                                                                                              
vLLM            ``0.30.0``                                 High-performance LLM inference and serving engine                                                                                                                              
vLLM-Ascend     ``0.30.0``                                 NPU vLLM Backend Adaptation                                                                                                                                                    
Megatron-LM     ``core_v0.18.2``                           Large-scale distributed training framework                                                                                                                                     
MindSpeed       ``26.2.0_core_r0.18.0``                    Adaptation and optimization components for Megatron-LM on Ascend NPU                                                                                                           
=============== ========================================== ===============================================================================================================================================================================

.. note::

   MegatronAdaptor uses ``26.2.0_core_r0.18.0``.
   MindSpeed-Bridge uses ``26.2.0_v0.5.0``.
   TransformerEngineNPU uses ``26.2.0_release_v2.17``.
   MindSpeed-Ops uses ``26.2.0``.

This table aligns torch, torch_npu, torchvision, torchaudio, triton-ascend, and transformers according to the `vLLM-Ascend 0.30.0 installation dependencies <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/requirements.txt>`_; xgrammar uses the `vLLM 0.30.0 dependency range <https://github.com/vllm-project/vllm/blob/v0.30.0/requirements/common.txt>`_.
   Use the Triton implementation provided by triton-ascend; you do not need to install the triton package separately.
   Currently, there is a FastAPI constraint conflict between the two upstream projects: vLLM requires ``>=0.133.0,<0.137.0``, and vLLM-Ascend requires ``<0.124.0``.
   No version satisfies both simultaneously. You need to resolve this conflict first, then use ``pip check`` to check the final environment and verify runtime compatibility.
   vLLM and SGLang share ``requirements-npu.txt``; vLLM additionally installs ``triton-ascend==3.6.0.post2`` after all dependencies are installed, and SGLang keeps the original dependency version.


Pre-installation preparation (HDK & CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is a heterogeneous computing architecture for NPUs. The following are the A3 installation instructions for the ARM platform. Follow these instructions to download and install HDK and CANN. Alternatively, download and install them from the `CANN community <https://www.hiascend.com/cann/download>`_ based on your system hardware model.

.. code:: bash

   # Configure the user group
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # Install dependencies and configure the repository
   sudo yum makecache
   sudo yum install -y gcc python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r) 
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && yum makecache
   # Install the NPU driver
   sudo yum install -y Atlas-A3-hdk-npu-driver-26.2.rc1
   # Install the Toolkit. You can specify --install-path to customize the path.
   sudo yum install -y Ascend-cann-toolkit-9.2.1
   sudo yum install -y Ascend-cann-A3-ops-9.2.1
   # Verify the installation
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python3 -c "import acl;print(acl.get_soc_name())"

Source code installation
^^^^^^^^^^^^^^^^^^^^^^^^

We provide a one-click deployment `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_vllm_mcore_npu.sh>`__ based on conda. The script installs the environment step by step. If you encounter an installation error during the process, check the cause based on the error message of the current step. Alternatively, leave us a message through an issue, and we will resolve it as soon as possible.

.. note::

   When you enable the Megatron backend, the installation script automatically applies the
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_ to Megatron-Bridge ``v0.5.0``.
   In the Transformers ``5.14.1`` environment used in this guide, the patch preserves the existing native Qwen3-ASR registration,
   and skips the built-in AutoConfig, AutoModel, and AutoProcessor registrations when the configuration is already registered,
   to avoid the ``qwen3_asr`` duplicate registration error when importing Megatron-Bridge.
   When running the installation script, keep this patch file in the cloned verl repository.

   The installation script also installs the FLA NPU backend (version ``26.9.1``) required by vLLM-Ascend.
   Before running the script, set ``FLA_NPU_DEVICE``: use ``a2`` for A2 and ``a3`` for A3,
   to install ``flash-linear-attention-npu-a2`` or ``flash-linear-attention-npu-a3``, respectively.
   Both the FSDP and Megatron installation methods install this dependency.

.. code:: bash

   # Note: When installing on the x86 platform, configure an additional source for pip using the following command:
   # pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
   # Enable the CANN environment. If you have customized the CANN path, modify the following enable command according to your custom path.
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   conda create -n verl-vllm-npu python=3.12 -y
   conda activate verl-vllm-npu
   git clone --recursive https://github.com/verl-project/verl.git
   # Select a2 or a3 based on your actual hardware. The following uses A3 as an example.
   export FLA_NPU_DEVICE=a3
   bash verl/scripts/install_vllm_mcore_npu.sh
   # If you only need to use the FSDP backend
   # USE_MEGATRON=0 bash verl/scripts/install_vllm_mcore_npu.sh

Log filtering
^^^^^^^^^^^^^^^^^^^^^^^^
If you encounter a large number of alias deprecation warnings when using transformers, add an environment variable to filter redundant logs.

.. code:: bash

   export TRANSFORMERS_VERBOSITY=error

3. Custom installation - SGLang + FSDP/Megatron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

=============== ======================================= =================================================================================================================================================================================
Dependencies    Version                                 Description                                                                                                                                                                      
=============== ======================================= =================================================================================================================================================================================
HDK             ``25.5.0``                              NPU hardware driver and firmware                                                                                                                                                 
CANN            ``>=8.5.0``                             CANN software helps developers develop and run AI services on the Ascend software and hardware platform.                                                                         
Python          ``>=3.12``\ , ``3.12`` is recommended                                                                                                                                                                                    
torch           ``2.8.0``                               PyTorch deep learning framework base package                                                                                                                                     
torch_npu       ``2.8.0.post2``                         NPU PyTorch Adapter Plugin                                                                                                                                                       
SGLang          ``v0.5.10``                             High-performance LLM inference engine                                                                                                                                            
triton          ``3.5.0``                               Triton, for writing custom operators                                                                                                                                             
triton-ascend   ``3.2.2``                               For NPU Triton adaptation, refer to the `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_sglang_mcore_npu.sh>`__ for installation commands.  
transformers    ``5.10.4``                              The Hugging Face large model library provides model architectures and pre-trained weights.                                                                                       
Megatron-LM     ``core_r0.18.0``                        Large-scale distributed training framework                                                                                                                                       
MindSpeed       ``core_r0.18.0``                        Adaptation and optimization components for Megatron-LM on Ascend NPU                                                                                                             
=============== ======================================= =================================================================================================================================================================================

The Ascend Megatron dependency combination uses ``install_sglang_mcore_npu.sh`` as the baseline:
Megatron-LM, MindSpeed, and MegatronAdaptor use ``core_r0.18.0``,
Megatron-Bridge uses ``v0.5.0``; MindSpeed-Bridge uses the default branch of the repository,
and currently no tag or commit is pinned. The SGLang installation script and the current CI image build file use the same combination.


Pre-installation preparation (HDK & CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is a heterogeneous computing architecture on the NPU. The following are the A3 installation instructions for the ARM platform. Refer to the following instructions to download and install HDK and CANN. Alternatively, download and install them from the `CANN community <https://www.hiascend.com/cann/download?versionId=680&ids=d803%2Ch0501%2Ch0601%2Ch0702>`_ based on your system hardware model.

.. code:: bash

   # Configure the user group
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # Install dependencies and configure the source
   sudo yum makecache
   sudo yum install -y gcc python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r) 
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && yum makecache
   # Install the NPU driver
   sudo yum install -y Atlas-A3-hdk-npu-driver-25.5.0
   # Install the Toolkit. You can specify --install-path to customize the path
   sudo yum install -y Ascend-cann-toolkit-8.5.0
   sudo yum install -y Ascend-cann-A3-ops-8.5.0
   # Verify the installation
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python3 -c "import acl;print(acl.get_soc_name())"

Source code installation
^^^^^^^^^^^^^^^^^^^^^^^^

We provide a conda-based one-click deployment `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_sglang_mcore_npu.sh>`__. The script installs the environment step by step. If you encounter an installation error midway, check the cause based on the error message of the current step. Alternatively, leave us a message using an issue, and we will resolve it as soon as possible.

.. code:: bash

   # Note: When installing on the x86 platform, pip requires an additional source. The command is as follows:
   # pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
   # Enable the CANN environment. If you have customized the CANN path, modify the following enable command based on your custom path.
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   conda create -n verl-sgl-npu python=3.12 -y
   conda activate verl-sgl-npu
   git clone --recursive https://github.com/verl-project/verl.git
   bash verl/scripts/install_sglang_mcore_npu.sh
   # If you only need to use the FSDP backend
   # USE_MEGATRON=0 bash verl/scripts/install_sglang_mcore_npu.sh

Precautions for using SGLang
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When using the SGLang backend on the current NPU, add the following environment variables:

.. code:: bash

   # Support NPU single-device multi-process
   export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
   export HCCL_NPU_SOCKET_PORT_RANGE=61000-60050

   # Work around the issue where Ray cannot identify device availability through the is_npu_available interface on the device side
   export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

   # Define based on the current device and the required number of devices
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
   # in A3
   # export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

   # Required when enabling inference EP
   export SGLANG_DEEPEP_BF16_DISPATCH=1

Appendix
----------------

Notes on ecosystem libraries not currently supported by Ascend NPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

verl currently does not support the following Ascend ecosystem libraries:

+------------------+--------------------------------------------------+
| Software         | Description                                      |
+==================+==================================================+
| ``flash_attn``   | Flash attention acceleration cannot be enabled   |
|                  | through a standalone ``flash_attn`` package.     |
|                  | It can be used through transformers.             |
+------------------+--------------------------------------------------+
