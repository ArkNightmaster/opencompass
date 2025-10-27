# This config is used to evaluate FinanceIQ benchmark
from mmengine.config import read_base
import os.path as osp
from opencompass.runners import LocalRunner, VOLCRunner
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner
from opencompass.tasks import OpenICLInferTask, OpenICLEvalTask

with read_base():
    # FinanceIQ Dataset
    # from opencompass.configs.datasets.FinanceIQ.FinanceIQ_gen_zeroshot_shortcot import financeIQ_datasets  # noqa: F401, F403

    from opencompass.configs.datasets.OpenFinData.OpenFinData_gen_shortcot import OpenFinData_datasets  # noqa: F401, F403

# models config
from opencompass.models import HuggingFaceCausalLM
max_len = 16384

models = [
    dict(
        type=HuggingFaceCausalLM,
        abbr='Qwen2.5-7B-Instruct',
        path='/data1/Qwen2.5-7B-Instruct',           # 本地模型则替换为本地路径
        tokenizer_path='/data1/Qwen2.5-7B-Instruct', # 本地模型同上
        tokenizer_kwargs=dict(padding_side='left', truncation_side='left'),

        max_seq_len=max_len,
        max_out_len=4096*2,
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

# 测试阶段，仅仅选取FinanceIQ和OpenFinData的其中一个子集
# datasets = [financeIQ_datasets[:2], OpenFinData_datasets[:2]]

# Configure max output length for datasets
for dataset in datasets:
    dataset['infer_cfg']['inferencer']['max_out_len'] = 8192

# summary
summarizer = dict(
    dataset_abbrs = [
        # FinanceIQ 各个子集
        'FinanceIQ-注册会计师（CPA）',
        'FinanceIQ-银行从业资格',
        'FinanceIQ-证券从业资格',
        'FinanceIQ-基金从业资格',
        'FinanceIQ-保险从业资格CICE',
        'FinanceIQ-经济师',
        'FinanceIQ-税务师',
        'FinanceIQ-期货从业资格',
        'FinanceIQ-理财规划师',
        'FinanceIQ-精算师-金融数学',
        ['FinanceIQ', 'naive_average'],  # 所有 FinanceIQ 子集的平均分
        '',
        'OpenFinData-emotion_identification',
        'OpenFinData-entity_disambiguation',
        'OpenFinData-financial_facts',
        'OpenFinData-data_inspection',
        'OpenFinData-financial_terminology',
        'OpenFinData-metric_calculation',
        'OpenFinData-value_extraction',
        'OpenFinData-intent_understanding',
        'OpenFinData-entity_recognition',
        ['OpenFinData', 'naive_average'],  # 所有 OpenFinData 子集的平均分
    ],
    summary_groups=[
        {
            'name': 'FinanceIQ',
            'subsets': [
                'FinanceIQ-注册会计师（CPA）',
                'FinanceIQ-银行从业资格',
                'FinanceIQ-证券从业资格',
                'FinanceIQ-基金从业资格',
                'FinanceIQ-保险从业资格CICE',
                'FinanceIQ-经济师',
                'FinanceIQ-税务师',
                'FinanceIQ-期货从业资格',
                'FinanceIQ-理财规划师',
                'FinanceIQ-精算师-金融数学',
            ]
        },
        {
            'name': 'OpenFinData',
            'subsets': [
                'OpenFinData-emotion_identification',
                'OpenFinData-entity_disambiguation',
                'OpenFinData-financial_facts',
                'OpenFinData-data_inspection',
                'OpenFinData-financial_terminology',
                'OpenFinData-metric_calculation',
                'OpenFinData-value_extraction',
                'OpenFinData-intent_understanding',
                'OpenFinData-entity_recognition',
            ]
        }
    ],
)

work_dir = 'outputs/financeiq/Qwen2.5-7B-Instruct'
