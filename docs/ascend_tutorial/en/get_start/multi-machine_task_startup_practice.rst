Multi-Machine Task Startup Guide
===================================

Last updated: 07/28/2026.

Introduction
----------------------------------

In large-scale model training scenarios, a single machine often cannot meet the computing power requirements, so multi-machine collaborative training is required. verl implements distributed scheduling using the Ray framework. To successfully launch multi-machine training tasks, you must correctly start the Ray cluster on multiple nodes and configure the Ascend NPU environment variables.

This guide helps you understand the following:

1. Prerequisites
2. Launching multi-machine tasks

Prerequisites
-----------------------------------

1. Environment and Network Configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before multi-machine training, ensure that all nodes meet the following conditions:

- Each node has completed the environment setup according to the `Ascend Installation Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/install_guidance.html>`_, and the versions of key components such as verl, Ray, PyTorch, torch-npu, and CANN are consistent
- The training network segments between nodes are connected, and you can access the Ray ports, Dashboard ports, and the HCCL port range configured later. The ``ping`` command can only verify basic connectivity. If a firewall is enabled on the cluster, you must also confirm that TCP ports are not blocked
- Keep the training script paths and model/data/checkpoint paths consistent across all nodes (using a shared file system such as NFS is recommended)
- Each node has completed the installation of the NPU driver and CANN software stack, and ``npu-smi info`` can properly identify the devices
- Keep the system time of each node synchronized as much as possible to avoid timeline inconsistencies during log and task troubleshooting

2. Obtain the communication network interface card
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Multi-machine communication depends on correct network interface configuration. On each node, first check the available network interfaces and their IPv4 addresses:

.. code-block:: bash

  ip -o -4 addr show scope global | awk '{print $2, $4}'

Select the network interface card used for multi-machine training communication, and record the corresponding network interface card name for each node. If you have determined the master node IP address, you can also run the following command on each node to view the network interface card used to access the master node:

.. code-block:: bash

  MASTER_ADDR="IP FOR MASTER NODE"
  ip route get "$MASTER_ADDR" | awk '{for (i = 1; i <= NF; i++) if ($i == "dev") {print $(i + 1); exit}}'

Use this network interface name for ``HCCL_SOCKET_IFNAME`` and ``GLOO_SOCKET_IFNAME`` in subsequent configurations, and for ``SOCKET_IFNAME`` in the startup script.

3. Confirm node roles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A multi-node cluster contains a **Master node** and several **Worker nodes**:

- **Master node**: Starts the Ray Head service, handles cluster scheduling, and triggers the training task after all worker nodes join
- **Worker node**: Registers with the master node and waits for task scheduling after joining the Ray cluster

Select one of the nodes as the primary node, and record its IP address.

Multi-machine task startup
-----------------------------------

1. Environment variable configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On **all nodes**, configure the following environment variables:

.. code-block:: bash

  # Ray log deduplication and detailed error output
  export RAY_DEDUP_LOGS=0
  export HYDRA_FULL_ERROR=1

  # Ascend NPU dispatch optimization. Set to 1 for graph mode, and set to 2 for non-graph mode.
  export TASK_QUEUE_ENABLE=1

  # HCCL communication timeout configuration (unit: seconds), increase appropriately based on the model size
  export HCCL_ASYNC_ERROR_HANDLING=0
  export HCCL_EXEC_TIMEOUT=3600
  export HCCL_CONNECT_TIMEOUT=3600

  # Configure the HCCL port range to avoid port conflicts
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

  # NPU visible device configuration
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

  # Communication network interface configuration. Replace with the actual network interface name for the current node.
  export HCCL_SOCKET_IFNAME="SOCKET IFNAME FOR CURRENT NODE"
  export GLOO_SOCKET_IFNAME="SOCKET IFNAME FOR CURRENT NODE"

  # File descriptor limit
  ulimit -n 32768

  # Optional configuration
  # Disable Hugging Face asynchronous weight loading to avoid excessive host memory peaks during model loading in some environments
  export HF_DEACTIVATE_ASYNC_LOAD=1

2. Write a multi-machine startup script
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following script can be executed on all nodes. The script automatically determines the primary or secondary node role based on the current node IP:

.. code-block:: bash

  # Clean up Ray processes that might remain from the previous training
  pkill -9 python
  ray stop --force
  rm -rf /tmp/ray

  # ====== Configuration that you need to modify ======
  # Training script path
  DEFAULT_SH="./run_*.sh"
  echo "Use $DEFAULT_SH"

  # Number of nodes and NPUs per node
  NNODES=2
  NPUS_PER_NODE=16

  # Master node IP
  MASTER_ADDR="IP FOR MASTER NODE"

  # Communication network interface card of the current node
  SOCKET_IFNAME="Your SOCKET IFNAME"
  # ====== End of Configuration ======

  # Get the current node IP
  CURRENT_IP=$(ifconfig $SOCKET_IFNAME | grep -Eo 'inet (addr:)?([0-9]{1,3}\.){3}[0-9]{1,3}' | awk '{print $NF}')

  if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
    # ====== Master node ======
    ray start --head --port 6766 --dashboard-host=$MASTER_ADDR --node-ip-address=$CURRENT_IP --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}'

    while true; do
        ray_status_output=$(ray status)
        npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
        npu_count_int=$(echo "$npu_count" | awk '{print int($1)}')
        device_count=$((npu_count_int / $NPUS_PER_NODE))

        if [ "$device_count" -eq "$NNODES" ]; then
            echo "Ray cluster is ready with $device_count devices (from $npu_count NPU resources), starting Python script."
            ray status
            bash $DEFAULT_SH
            break
        else
            echo "Waiting for Ray to allocate $NNODES devices. Current device count: $device_count"
            sleep 5
        fi
    done
  else
    # ====== Worker node ======
    while true; do
        ray start --address="$MASTER_ADDR:6766" --resources='{"NPU": '$NPUS_PER_NODE'}' --node-ip-address=$CURRENT_IP

        ray status
        if [ $? -eq 0 ]; then
            echo "Successfully connected to the Ray cluster!"
            break
        else
            echo "Failed to connect to the Ray cluster. Retrying in 5 seconds..."
            sleep 5
        fi
    done
  fi

  sleep 600

**Script configuration parameters:**

.. list-table::
   :header-rows: 1

   * - Parameter
     - Description
   * - ``DEFAULT_SH``
     - The path of the configuration shell script used for training, such as ``run_qwen3moe-30b_grpo_megatron_vllm_npu.sh``
   * - ``NNODES``
     - The number of nodes participating in training
   * - ``NPUS_PER_NODE``
     - The number of NPUs per node. For example, Atlas A3 training products typically use 16.
   * - ``MASTER_ADDR``
     - The IP address of the master node. This parameter must be the same across all nodes.
   * - ``SOCKET_IFNAME``
     - The name of the communication network interface card for the current node. This parameter may vary across nodes.

3. Start training
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Save the preceding script as ``ray_start.sh``, and run it on **all nodes** separately:

.. code-block:: bash

  bash ray_start.sh

Recommended execution order:

1. First, start the script on the **master node** and wait for the Ray Head service to be ready.
2. Then, start the script on each **worker node**. The worker nodes automatically register with the master node.
3. After the master node detects that all nodes have joined, it automatically triggers the training task.

4. Monitor training status
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After training starts, monitor it using the following methods:

**Ray Dashboard**

Access ``http://<MASTER_ADDR>:8260`` in a browser to view the Ray cluster status, resource usage, and task execution status.

**Viewing from the command line**

.. code-block:: bash

  ray status

**Training logs**

The output location of the training logs depends on the training script pointed to by ``DEFAULT_SH``. If a log file is configured in the training script, use the following command to view it in real time:

.. code-block:: bash

  tail -f <TRAINING_LOG_PATH>
