# This config is used to evaluate FinanceIQ benchmark
from mmengine.config import read_base
import os.path as osp
from opencompass.runners import LocalRunner, VOLCRunner
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner
from opencompass.tasks import OpenICLInferTask, OpenICLEvalTask


with read_base():
    from opencompass.configs.datasets.PubMedQA.PubMedQA_llmjudge_gen_f00302 import PubMedQA_datasets

    from opencompass.configs.datasets.medmcqa.medmcqa_gen import medmcqa_datasets

# models config
from opencompass.models import HuggingFaceCausalLM
max_len = 32768

models = [
    dict(
        type=HuggingFaceCausalLM,
        abbr='DeepSeek-R1-Distill-Qwen-7B',
        path='/data1/DeepSeek-R1-Distill-Qwen-7B',           # 本地模型则替换为本地路径
        tokenizer_path='/data1/DeepSeek-R1-Distill-Qwen-7B', # 本地模型同上
        tokenizer_kwargs=dict(padding_side='left', truncation_side='left'),

        max_seq_len=max_len,
        max_out_len=16384,
        batch_size=8,                  # 评测批大小（非 vLLM engine 并发）
        run_cfg=dict(num_gpus=2),      # 与你实际使用 GPU 数一致

        # 采样参数要放到顶层的 generation_kwargs，供 -a vllm 转换后传给 vLLM SamplingParams
        generation_kwargs=dict(
            temperature=0.7,
            top_p=0.95,
            # top_k=20,
            min_p=0.0,
            # max_new_tokens 会由 OpenCompass 用 max_out_len 统一控制，这里不必重复
            # n=4,
            repetition_penalty=1.1,
        ),

        # 这里的内容会在 -a vllm 时并入 vLLM 的 LLM(...) 初始化参数
        model_kwargs=dict(
            trust_remote_code=True,
            dtype='bfloat16',            # 也可 'auto' / 'float16'
            gpu_memory_utilization=0.9, # 显存占用比，视机器调小可缓解 OOM
            # 不需要写 tensor_parallel_size/max_model_len，CLI 会自动设置
            # tensor_parallel_size=1,
            enforce_eager=True,
            
        ),
    ),
]

# datasets config
datasets = sum(
    (v for k, v in locals().items() if k.endswith('_datasets')),
    [],
)


# summary
summarizer = dict(
    dataset_abbrs = [
        'PubMedQA',
        'medmcqa'
    ],
    summary_groups=[
        {
            'name': 'PubMedQA',
            'subsets': [
                'PubMedQA',
            ]
        },
        {
            'name': 'medmcqa',
            'subsets': [
                'medmcqa',
            ]
        }
    ],
)

work_dir = 'outputs/3med/DeepSeek-R1-Distill-Qwen-7B'
