# Model evaluation

Last updated: 07/14/2026.

The steps are the same for different models. This section lists them using Qwen3-30B as an example.

You can evaluate the model using AISBench. This tool supports evaluation across multiple inference backends, such as vLLM and SGLang.

## 1. Installation methods

~~~bash
git clone https://gitee.com/aisbench/benchmark.git
cd benchmark
pip install -e .
~~~~~~~~~~~~~~~~

## 2. Download the evaluation dataset

~~~bash
cd path/to/benchmark/ais_bench/datasets
wget https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/math.zip
unzip math.zip
rm math.zip
~~~~~~~~~~~

## 3. Weight conversion

Currently, verl supports using mbridge to directly save model weights in the Hugging Face format, which you can use without conversion.

If the model weights are not in HF format, convert them to HF format first, and then perform the evaluation.

For this, refer to the native verl [conversion method](../../../../../docs/advance/checkpoint.rst).

## 4.vLLM Inference Evaluation

**Start the vllm_server service**

Start the inference server using the following command, and modify the `model` and `tensor-parallel-size` parameters.

model: The address of the Hugging Face model saved after the post-training weight conversion.

tensor-parallel-size: The number of tensor parallelism replicas. We recommend keeping TP consistent with the infer configuration during training.

data-parallel-size: The number of data parallel replicas. It is recommended to keep DP consistent with the infer configuration during training. The default value is 1.

port: You can set this to any idle port.

~~~bash
vllm serve /path/to/Qwen3-30B/ \
       --served-model-name auto \
       --gpu-memory-utilization 0.9 \
       --max-num-seqs 24 \
       --max-model-len 22528 \
       --max-num-batched-tokens 22528 \
       --enforce-eager \
       --trust-remote-code \
       --distributed_executor_backend=mp \
       --tensor-parallel-size 8 \
       --data-parallel-size 1 \
       --generation-config vllm \
       --port 8080
~~~

**Modify the AISBench inference configuration to start the vllm_client evaluation**

Edit `benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py` to configure AISBench to call vLLM using the streaming Chat interface. The following are example values. The total number of input and output tokens must be within the server-side `--max-model-len` limit. For parameter descriptions, refer to the [AISBench model configuration documentation](https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/base_tutorials/all_params/models.html).

~~~python
from ais_bench.benchmark.models import VLLMCustomAPIChatStream
from ais_bench.benchmark.utils.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr='vllm-api-stream-chat',
        path="",
        model="",
        request_rate = 0,  # Number of requests sent per second, 0 indicates no rate limit
        retry = 2,  # Maximum number of retries after connection failure
        host_ip = "localhost",
        host_port = 8080,  # Consistent with the --port of the vLLM server
        max_out_len = 512,  # Maximum number of tokens generated in a single response
        batch_size=1,  # Maximum number of requests sent simultaneously
        trust_remote_code=False,
        generation_kwargs = dict(
            temperature = 0.5,  # Sampling temperature, 0 indicates greedy decoding
            top_k = 10,  # Sample only from the top 10 tokens with the highest probabilities
            top_p = 0.95,  # Select candidate tokens by probability from high to low until the cumulative probability reaches 0.95
            seed = None,
            repetition_penalty = 1.03,  # When greater than 1, reduces the probability of previously appeared tokens being selected again
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
~~~

Open another terminal window to run the evaluation, and execute the evaluation command:

~~~bash
    ais_bench --models vllm_api_stream_chat --datasets math500_gen_0_shot_cot_chat_prompt
~~~

## 5.SGLang Inference Evaluation

Refer to the evaluation in [Ascend SGLang Best Practices](../../model_support/examples/ascend_sglang_best_practices.rst).
