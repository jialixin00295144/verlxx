# Ascend Performance Analysis Guide

Last updated: 02/24/2026.

## Background

Following the release of DeepSeek-R1, large language model (LLM) reinforcement learning (RL) training has gained widespread attention. In the Ascend NPU environment, the verl framework has accumulated extensive experience in performance tuning. This guide systematically summarizes the methodology for performance data collection and analysis. It helps you use the MindStudio toolchain more efficiently to optimize performance in reinforcement learning scenarios.

### Reinforcement Learning Computation Flow Overview

1. **Rollout**: Based on the input prompt sequence, the policy (actor) model generates responses (response sequences) through inference.
2. **ref logprob**: Based on the prompt and the generated response, the reference model calculates the ref logprob for KL divergence computation.
3. **logprob**: Based on the prompt and the generated response, the actor model calculates the logprob for importance sampling.
4. **reward**: Based on the prompt and the generated response, the reward model evaluates the reward value R_N.
5. **update**: Based on the calculated R_N, ref logprob, and logprob, the system computes the optimization function and policy gradient to update the actor model.

![rl_data_stream](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/rl_data_stream.png)

## Enabling the profiling tool

### Enabling Method

For the enablement and configuration tutorial, refer to the [Profiling collection guide](./ascend_profiling.rst).

## Performance Analysis Methodology

### Overall Performance Overview Analysis

#### 1. Long-running task and resource bubble analysis

- **Operation**: Use MindStudio Insight to load profiling data, automatically identify different computation stages, and locate long-running tasks and NPU resource bubbles through the RL tab pipeline graph
- **Value**: Quickly understand the time consumption proportion of different stages
- **Effect display**:

![Bubble_analysis](https://github.com/chengminhua/verl_data/raw/main/MindStudio_Insight_use/Bubble_analysis.png)

#### 2. Load balancing analysis

- **Operation**: View MSTX trace data directly through MindStudio Insight to observe the load balancing of different DP Ranks during the Rollout phase
- **Value**: Quickly identify load imbalance issues
- **Result display:**

![Load_Balancing_Analysis](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/Load_Balancing_Analysis.gif)

#### 3. Overall cluster performance analysis

- **Operation**: Use the rl_analysis feature of MSTT to generate a cluster Timeline thumbnail and observe the overall time consumption of each stage
- **Value**: Gain a macro-level understanding of cluster performance bottlenecks
- **Operation guide**: [rl_analysis user guide](https://gitcode.com/Ascend/mstt/blob/pre-research/profiler/msprof_analyze/docs/features/rl_analysis.md)
- **Result display**:

![Cluster%20Performance%20Analysis](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/Cluster%20Performance%20Analysis.png)

### Fine-grained analysis

#### Performance Analysis

- **Operation**: You can load profiling data using the MindStudio Insight Windows or Linux version.
- **Value**: MindStudio Insight supports analyzing task scheduling efficiency, operator execution performance, computing resource utilization, collective communication performance, and so on. Its Timeline view provides task decomposition and overlap analysis capabilities (**a core feature exclusive to MindStudio, not available in NV and other competing products, and an essential tool for AI tuning**), and supports mouse-based interactive analysis.
- **Result display**:

![performance%20analysis](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/performance%20analysis.png)

#### Memory Analysis

##### **Analyzing system memory changes using profiling combined with call stacks**

- **Operation**: Enable the call stack and memory view functions when collecting data.
- **Value**: Observe the memory allocation and release of the framework and CANN, and use the call stack to trace the frontend Python code.
- **Effect display**: Analyze memory changes using the call stack. The effect is as follows:

![in-memory%20analytics](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/in-memory%20analytics.gif)

##### **Performing in-depth memory analysis using the msleaks tool**

- **Procedure**: Refer to the [msleaks tool usage guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta1/devaids/msMemScope/docs/zh/user_guide/memory_analysis.md).
- **Value**: View the line chart of total framework memory allocations or the memory block graph, and map them to the call stack to deeply analyze memory usage.
- **Result display**:

![msleaks](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/msleaks.gif)

## Performance Analysis Cases

For detailed performance analysis, enable **level1** profiling. Otherwise, key operator information will be missing.

### 1. Host-bound diagnosis

Host bound refers to the phenomenon where the total CPU task volume exceeds the NPU execution time, causing bubbles during NPU execution. You can determine this by examining the Host2Device synchronization lines. If the lines are skewed, it indicates that the set signal arrives earlier than the wait signal, and the NPU executes as soon as it is ready, which is also device bound:

![host_bound_1](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/host_bound_1.png)

If the issue is diagnosed as host bound, you can enable CPU-side profiling to find the dispatch time of each operator. Note that you must find the accumulated CPU time instead of a single layer, because the first call takes a long time. For example, GmmSwigluQuant in the following figure takes 1 ms for the first call on the CPU. Subsequent calls only take 200 μs.

![host_bound_2](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/host_bound_2.png)

At this point, some operators are carrying the workload, while others are holding back performance. The latter outnumber the former. Prioritize **finding the top operators where the host time is greater than the device time; these operators are holding back performance**. You can assign them to the operator team for focused analysis.

### 2. Networking Rationality Analysis

Sometimes, the model architecture is not implemented in the most efficient way. This is easy to identify through profiling. The following section introduces the analysis approach and provides examples.

Generally, the major hot operators in LLMs are the matrix multiplication computations in Attention and FFN. Together, they may account for over 70% of the computation time during prefill and over 50% during decode. If the overall time ratio does not meet expectations, unexpected operators appear in profiling, or there are too many concatenation-type operators, analyze the model architecture. Check whether the operators are used incorrectly. Concatenation-type operators in particular are worth analyzing one by one.

For concatenation operators such as slice/split/concat and conversion operators such as transpose/cast, their existence often results from the preceding and following operators not being directly compatible. If the preceding operator can directly perform tail processing on the output, this often saves the launch overhead of one operator and one redundant read/write. However, such a change does not necessarily conform to the basic design principles of operators.

As a positive example, suppose a Matmul operation has an output shape of [m, n0 + n1]. After this, two slice operations are connected. Both take this [m, n0 + n1] tensor as input and produce outputs of [m, n0] and [m, n1] respectively. The first optimization approach is to replace the two slice operations with a single split operation. This reduces the time consumption by roughly half and releases the device memory of [m, n0 + n1] as early as possible. A further optimization approach is to split the matrix multiplication weights from [k, n0 + n1] into [k, n0] and [k, n1]. This divides the original matrix multiplication task into two (provided that the combined time consumption of these two does not degrade significantly compared to the previous one, and the core allocation strategy does not fail). This completely eliminates the slice/split operation.

![network_1](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/network_1.png)

Consider a counterexample: Rmsnorm(fp16)+Cast(fp16->fp32)+Matmul(fp32). Although the input and output of Rmsnorm are both fp16, it uses fp32 for internal calculations to ensure the precision of accumulation operations. If the Cast is fused into Rmsnorm, Rmsnorm can omit a final fp32->fp16 cast because it already uses fp32 internally. Together with the eliminated Cast, this saves two casts in total and avoids one precision loss. Although this seems to improve both precision and performance, Rmsnorm with fp16 input and fp32 output violates the principle. The principle requires that the core input and output must be of the same data type. Unless we can frequently find such structures in open-source models to prove their universality, the operator team does not allow creating such operators.

![network_2](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/network_2.png)

### 3. Operator Performance Preliminary Diagnosis

Use `"./ASCEND_PROFILER_OUTPUT/operator_details.csv"` to perform analysis and determine whether the operator has performance issues.

The Profiling tool calculates the average busy time (xxx_time) of these pipelines on different cores. It divides this time by the total kernel duration (task_duration) of the slowest core to obtain the pipeline utilization (xxx_ratio). Although these pipelines depend on each other and data transfer pipelines compete for bandwidth, you can overlap them if you design the operators properly. Therefore, you can preliminarily conclude that **when the execution time of an operator reaches a certain level, the operator should become bound to a specific pipeline**. That is, the utilization should reach a certain level. Empirically, when the execution time of a single operator reaches 50 μs, you can consider it bound to a pipeline, achieving a utilization rate of over 80%.

Using the following figure as an example, the first row is an FA operator, and the second row is a Matmul operator. The FA operator achieves a utilization rate of 88.1% on the vec pipeline. The Matmul operator achieves a utilization rate of 89.8% on the mac pipeline. Their performance is acceptable.

![Operator%20performance](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/Operator%20performance.png)

### 4. Affinity shape adjustment

For a model, hyperparameters are beyond your control. However, you can control factors such as concurrency, weight format, and sharding strategy to accommodate operators and maximize their performance. This section discusses adjustment directions worth trying on the model side, focusing on operator transfer efficiency and load balancing.

#### 4.1 Data movement efficiency-friendly shapes

MTE2 is a pipeline whose efficiency is severely affected by the shape. To ensure maximum data transfer efficiency for MTE2, ensure that at least one of the following two conditions is met:

**(1) The matrix being moved uses the nz format (optimal).
(2) The tail axis of the matrix being moved is 512-byte aligned and is not an integer multiple of 16 KB (approximately optimal).**

For weight matrices, during the inference phase, especially decode, we typically satisfy (1), and during the training phase, we typically satisfy (2). **If we cannot achieve (1), we must accommodate (2)**. Typical approaches include:

1、If condition (1) is not met, and the leading axis of the matrix is friendly while the trailing axis is not, perform a transpose on it.
2、Adjust the TP sharding strategy to avoid unfriendly trailing axes.

#### 4.2 Load-balancing-friendly shape

When the operator shape is small, operator semantics might prevent you from utilizing all cores. Even if all cores are enabled, load balancing can be poor. This section analyzes small shapes in the decode phase.

First, determine the number of cores on the current NPU card. If you are unsure, check the profiling results. If the numbers are 20 or 40, the card has 20 cores. Otherwise, it has 24 cores. In this case, the 24 cores actually represent a group consisting of one cube and two vectors. You can consider the cube as the primary core and the two vectors as secondary cores. If an operator is a pure vector operator, the concept of groups no longer applies. The 40 or 48 vector cores act as primary cores and independently fetch logical tasks.

For vector operators in large language models (LLMs), a common core allocation strategy is splitting along the highest dimension, which is the batch dimension. This strategy is common for operators performing reduction operations on lower dimensions (also known as the tail axis), such as norm and dynamic quantization operators. Another strategy is to flatten the entire tensor, which applies to operators that allow fine-grained splitting, such as element-wise operators. For the first strategy, you can focus on load balancing on the model side. For example, if you use a batch size of 48, but the hardware has 40 vector cores, the 40 cores will loop twice. In the second loop, most cores will have nothing to do. This batch size can be considered unfriendly. If you set the batch size to 64 or 80, the performance is expected to be lossless. In the same situation, if the card has 48 cores, you can consider this a very friendly batch size.

For cube operators, a common multi-core tiling strategy is to split the M and N axes using base blocks. The K axis is the accumulation axis, and splitting it introduces determinism issues. The most common tiling is baseM=128 and baseN=256. In the decode phase, the time consumption is basically all spent moving weights. This is because the M dimension of the activation is extremely small, and the M direction is likely split into only one block, so the right matrix only needs to be moved once. Therefore, within the range of M ≤ 128, you can increase M freely, which is basically lossless for performance. If M is greater than 128, consider (128, 256] as the next performance tier. In addition to M, the N axis tiling task also affects operator affinity. For example, the MLA preprocessing in deepseekR1 uses the same activation (shape [batch_size, 7168]) to perform matrix multiplication with two weights (shapes [7168, 1536] and [7168, 576]). When the batch_size is not large, even if baseN is reduced to 128, the N axis cannot fully utilize all cores. Therefore, the time consumption of each of these two matrix multiplications is approximately equal to the time consumption of the matrix multiplication with their weight N axes concatenated (shape [7168, 2112]). If you only consider model competitiveness, it is preferable to merge these two weights. Otherwise, the bandwidth utilization of the two small matrix multiplications will be very poor.

For the Attention operator, common core partitioning strategies are q_seqlen, batch_size, and kv_headnum. In the incremental phase, q_seqlen is merged by MTP and GQA multiples, but it usually does not exceed 128. It cannot be split to form a second task, so the parallelism is essentially batch_size * kv_headnum.

In summary, you can use the shape information and operator category to identify whether the operator has a load balancing issue. This helps you predict the split strategy and the batch strategy for maximum throughput.
