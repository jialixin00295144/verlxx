Ascend Installation Guide (Ascend 950PR&950DT products)
=======================================================

Last updated: 11/13/2026.


.. contents:: Contents
   :local:
   :depth: 2



Framework Backend Support
-------------------------

Currently, the NPU supports the deployment of the following common training and inference backends on Ascend 950PR&950DT products. You can directly obtain the published images from our `Ascend Image Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/dockerfile_build_guidance.html>`_, or perform a custom installation according to the following sections.

.. list-table::
   :header-rows: 1

   * - Inference engine
     - Training engine
   * - vLLM
     - FSDP/FSDP2/Megatron


Deployment Guide
----------------

1. Obtaining, building, and using Docker images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To reduce environment configuration and dependency installation work, use the existing image provided by `quay.io/ascend/verl <https://quay.io/repository/ascend/verl?tab=tags&tag=latest>`_ first.
If you need a custom environment, you can also build an image using the Dockerfile. For instructions on obtaining, building, and using the image, refer to
`Ascend Image Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/dockerfile_build_guidance.html>`_\ .


2. Custom installation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
=============== ========================= ==========================================================================================================
Dependencies    Version                   Description                                                                                               
=============== ========================= ==========================================================================================================
CANN            ``9.2.1``                 CANN software helps developers develop and run AI services on the Ascend software and hardware platform.  
Python          ``3.12``                  Python version                                                                                            
torch           ``2.10.0``                Base packages for the PyTorch deep learning framework                                                     
torch_npu       ``2.10.0.post7``          NPU PyTorch Adapter Plugin                                                                                
torchvision     ``0.25.0``                PyTorch image processing library                                                                          
torchaudio      ``2.10.0``                PyTorch audio processing library                                                                          
triton-ascend   ``3.6.0.post2``           NPU Triton Adaptation                                                                                     
transformers    ``5.14.1``                The Hugging Face large model library provides model architectures and pre-trained weights.                
xgrammar        ``>=0.2.1,<1.0.0``        vLLM structured output dependencies                                                                       
vLLM            ``0.30.0``                High-performance LLM inference and serving engine                                                         
vLLM-Ascend     ``0.30.0``                NPU vLLM backend adaptation                                                                               
Megatron-LM     ``core_v0.18.2``          Large-scale distributed training framework                                                                
MindSpeed       ``26.2.0_core_r0.18.0``   Adaptation and optimization components for Megatron-LM on Ascend NPU                                      
=============== ========================= ==========================================================================================================

.. note::

   MegatronAdaptor uses ``26.2.0_core_r0.18.0``.
   MindSpeed-Bridge uses ``26.2.0_v0.5.0``.
   TransformerEngineNPU uses ``26.2.0_release_v2.17``.
   MindSpeed-Ops uses ``26.2.0``.

The runtime dependencies in this table align with the `vLLM-Ascend 0.30.0 installation dependencies <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/requirements.txt>`_; xgrammar uses the `vLLM 0.30.0 dependency scope <https://github.com/vllm-project/vllm/blob/v0.30.0/requirements/common.txt>`_.
   Use the Triton implementation provided by triton-ascend; you do not need to install the triton package separately.
   Currently, a FastAPI constraint conflict exists between the two upstreams: vLLM requires ``>=0.133.0,<0.137.0``, and vLLM-Ascend requires ``<0.124.0``,
   and no version satisfies both. Resolve this conflict first, then use ``pip check`` to check the final environment and verify runtime compatibility.


For the Megatron training backend, also install the following Bridge components:

.. list-table::
   :header-rows: 1

   * - Dependency
     - Version
     - Description
   * - Megatron-Bridge
     - ``v0.5.0``
     - Model construction and Hugging Face weight conversion
   * - MindSpeed-Bridge
     - ``26.2.0_v0.5.0``
     - Ascend adaptation for Megatron-Bridge


Pre-installation Preparation (CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is a heterogeneous computing architecture on NPUs. The following are the installation instructions for the 950PR&DT series products on the ARM platform. Follow these instructions to download and install HDK and CANN. Alternatively, download and install them from the `CANN community <https://www.hiascend.com/cann/download>`_ based on your system hardware model.

.. code:: bash


   # Install dependencies and configure the repository
   sudo yum makecache
   sudo yum install -y gcc python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r) 
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && yum makecache
   # Install the Toolkit. Specify --install-path to customize the path.
   sudo yum install Ascend-cann-toolkit-9.2.1
   sudo yum install Ascend-cann-950-ops-9.2.1
   # Verify the installation
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python3 -c "import acl;print(acl.get_soc_name())"


Source code installation
^^^^^^^^^^^^^^^^^^^^^^^^

vLLM inference backend support
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code:: bash

    # Install vllm
    git clone https://github.com/vllm-project/vllm.git
    cd vllm
    git checkout v0.30.0
    VLLM_TARGET_DEVICE=empty pip install -v -e .
    cd ..

    # Install vllm-ascend
    # Before installation, source the CANN environment: source /usr/local/Ascend/cann/set_env.sh
    git clone https://github.com/vllm-project/vllm-ascend.git
    cd vllm-ascend
    git checkout releases/v0.30.0
    git submodule update --init --recursive
    pip install -r requirements.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/ --trusted-host triton-ascend.osinfra.cn
    COMPILE_CUSTOM_KERNELS=1 pip install --no-build-isolation --no-deps -v -e .
    cd ..


Megatron Training Backend Support
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. note::

   When using Megatron-Bridge ``v0.5.0`` with the Transformers ``5.14.1`` environment, apply the
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_.
   When Transformers provides the native Qwen3-ASR configuration, the patch skips the built-in AutoConfig,
   AutoModel, and AutoProcessor registration. This prevents the ``qwen3_asr`` duplicate registration error during import.
   The verl dependency installation command below applies this patch only to the existing Megatron-Bridge directory after you clone verl.
   If you use only FSDP, skip this step. If you use Megatron, place the Megatron-Bridge and verl source directories in the same parent directory.

.. code:: bash

    # Download MindSpeed, switch to the specified commit-id, and download Megatron-related dependencies
    git clone https://gitcode.com/Ascend/MindSpeed.git
    cd MindSpeed && git checkout 26.2.0_core_r0.18.0 && cd ..
    git clone --depth 1 --branch core_v0.18.2 https://github.com/NVIDIA/Megatron-LM.git
    git clone --depth 1 --branch 26.2.0_core_r0.18.0 https://gitcode.com/ascend/MegatronAdaptor.git
    git clone --depth 1 --branch 26.2.0_release_v2.17 https://gitcode.com/ascend/TransformerEngineNPU.git
    git clone --depth 1 --branch 26.2.0 https://gitcode.com/ascend/MindSpeed-Ops.git
    git clone --depth 1 --branch 26.2.0_v0.5.0 https://gitcode.com/ascend/MindSpeed-Bridge.git
    git clone --depth 1 --branch v0.5.0 https://github.com/NVIDIA-NeMo/Megatron-Bridge.git

    # Install Megatron and Ascend adaptation components
    pip install -e Megatron-LM
    pip install -e MegatronAdaptor
    pip install -e TransformerEngineNPU --no-build-isolation
    pip install -e MindSpeed
    pip install -e MindSpeed-Ops --no-build-isolation --no-deps
    pip install -r MindSpeed-Bridge/requirements.txt
    pip install -e MindSpeed-Bridge --no-deps
    pip install -e Megatron-Bridge --no-build-isolation --no-deps

    # Restore the inference dependency versions to prevent overwriting during training dependency installation
    pip install torch_npu==2.10.0.post7 transformers==5.14.1 "xgrammar>=0.2.1,<1.0.0"

Installing verl dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code:: bash

    git clone --recursive https://github.com/verl-project/verl.git
    # Apply the compatibility patch only if Megatron-Bridge has been cloned
    if [ -d Megatron-Bridge ]; then
        git -C Megatron-Bridge apply --unidiff-zero \
            "$(pwd)/verl/docker/ascend/patches/megatron_bridge_qwen3_asr.patch"
    fi
    cd verl
    pip install -e .
    pip install -r requirements-npu.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/ --trusted-host triton-ascend.osinfra.cn
    # Restore the Triton version required by vLLM
    pip install triton-ascend==3.6.0.post2 --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/ --trusted-host triton-ascend.osinfra.cn
    # Install the FLA NPU backend for Ascend 950 (required by both FSDP and Megatron)
    pip install --no-deps "flash-linear-attention-npu-a5==26.9.1" \
        --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi


Log Filtering
^^^^^^^^^^^^^^^^^^^^^^^^
When using transformers, if many alias deprecation warnings appear, you can add an environment variable to filter redundant logs.

.. code:: bash

   export TRANSFORMERS_VERBOSITY=error
