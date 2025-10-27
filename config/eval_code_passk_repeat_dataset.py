# This config is used for pass@k evaluation with dataset repetition
# That model cannot generate multiple response for single input
from mmengine.config import read_base

from opencompass.datasets import MBPPDatasetV2, MBPPPassKEvaluator
from opencompass.models import HuggingFaceCausalLM
from opencompass.partitioners import SizePartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLInferTask

with read_base():
    from opencompass.configs.datasets.humaneval.humaneval_repeat10_gen_8e312c import humaneval_datasets
    from opencompass.configs.datasets.mbpp.mbpp_repeat10_gen_830460 import mbpp_datasets

humaneval_datasets[0]['num_repeats'] = 4
mbpp_datasets[0]['num_repeats'] = 4
mbpp_datasets[0]['type'] = MBPPDatasetV2
mbpp_datasets[0]['eval_cfg']['evaluator']['type'] = MBPPPassKEvaluator
mbpp_datasets[0]['reader_cfg']['output_column'] = 'test_column'

datasets = []
datasets += humaneval_datasets
datasets += mbpp_datasets

# models config
max_len = 16384

models = [
    dict(
        type=HuggingFaceCausalLM,
        abbr='qwen3-30b-a3b-hf',
        path='/aifs4su/gov/models/Qwen3-30B-A3B',           # 本地模型则替换为本地路径
        tokenizer_path='/aifs4su/gov/models/Qwen3-30B-A3B', # 本地模型同上
        tokenizer_kwargs=dict(padding_side='left', truncation_side='left'),

        max_seq_len=max_len,
        max_out_len=8192,
        batch_size=8,                  # 评测批大小（非 vLLM engine 并发）
        run_cfg=dict(num_gpus=4),      # 与你实际使用 GPU 数一致

        # 采样参数要放到顶层的 generation_kwargs，供 -a vllm 转换后传给 vLLM SamplingParams
        generation_kwargs=dict(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            # max_new_tokens 会由 OpenCompass 用 max_out_len 统一控制，这里不必重复
            n=4,
        ),

        # 这里的内容会在 -a vllm 时并入 vLLM 的 LLM(...) 初始化参数
        model_kwargs=dict(
            trust_remote_code=True,
            dtype='bfloat16',            # 也可 'auto' / 'float16'
            gpu_memory_utilization=0.92, # 显存占用比，视机器调小可缓解 OOM
            # 不需要写 tensor_parallel_size/max_model_len，CLI 会自动设置
            tensor_parallel_size=4,
            enforce_eager=True,
            
        ),
    ),
]

infer = dict(
    partitioner=dict(type=SizePartitioner, max_task_size=600),
    runner=dict(type=LocalRunner,
                max_num_workers=16,
                task=dict(type=OpenICLInferTask)),
)
