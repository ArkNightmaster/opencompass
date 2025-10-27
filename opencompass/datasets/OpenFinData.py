import json
import os.path as osp

from datasets import Dataset

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET
from opencompass.utils import get_data_path

from pypinyin import lazy_pinyin, slug, Style, pinyin

from .base import BaseDataset


@LOAD_DATASET.register_module()
class OpenFinDataDataset(BaseDataset):

    @staticmethod
    def load(path: str, name: str):
        path = get_data_path(path, local_mode=True)
        with open(osp.join(path, f'{name}.json'), 'r') as f:
            data = json.load(f)
            return Dataset.from_list(data)


@ICL_EVALUATORS.register_module()
class OpenFinDataKWEvaluator(BaseEvaluator):

    def __init__(self, ):
        super().__init__()

    def score(self, predictions, references):
        assert len(predictions) == len(references)

        scores = []
        results = dict()

        for i in range(len(references)):
            all_hit = True
            judgement = references[i].split('、')
            for item in judgement:
                if item not in predictions[i]:
                    all_hit = False
                    break
            if all_hit:
                scores.append(True)
            else:
                scores.append(False)

        results['accuracy'] = round(sum(scores) / len(scores), 4) * 100
        return results

@ICL_EVALUATORS.register_module() 
class OpenFinDataKWEvaluator_WithPinyin(BaseEvaluator):

    def __init__(self):
        super().__init__()

    def _get_pinyin_variations(self, chinese_word):
        """
        根据中文词生成多种可能的拼音格式变体。
        例如: "姚晓琴" -> {'姚晓琴', 'yao xiao qin', 'Yao Xiao Qin', 'Yao Xiaoqin', 'yaoxiaoqin'}
        """

        variations = {chinese_word}

        # 1. 默认风格: e.g., [['yáo'], ['xiǎo'], ['qín']]
        pinyin_list = [item[0] for item in pinyin(chinese_word, style=Style.NORMAL)]
        
        # 变体a: 小写 + 空格 (e.g., "yao xiao qin")
        pinyin_spaced_lower = ' '.join(pinyin_list)
        variations.add(pinyin_spaced_lower)

        # 变体b: 首字母大写 + 空格 (e.g., "Yao Xiao Qin")
        pinyin_spaced_capitalized = ' '.join([p.capitalize() for p in pinyin_list])
        variations.add(pinyin_spaced_capitalized)

        # 变体c: 首字母大写 + 无空格 (e.g., "YaoXiaoqin")
        # 为保持姓和名的格式，我们通常只大写第一个字
        pinyin_capitalized_joined = ''.join([p.capitalize() for p in pinyin_list])
        # 更常见的姓名格式是 "Yao Xiaoqin"
        if len(pinyin_list) > 1:
            pinyin_name_style = pinyin_list[0].capitalize() + ''.join(pinyin_list[1:]).capitalize()
            pinyin_name_style_v2 = pinyin_list[0].capitalize() + ''.join(pinyin_list[1:])
            variations.add(pinyin_name_style)
            variations.add(pinyin_name_style_v2)


        # 变体d: 全小写 + 无空格 (e.g., "yaoxiaoqin")
        pinyin_lower_joined = ''.join(pinyin_list)
        variations.add(pinyin_lower_joined)
        
        return variations


    def score(self, predictions, references):
        """
        计算得分。
        - predictions (list[str]): 模型预测的字符串列表。
        - references (list[str]): 标准答案字符串列表，关键词用 '、' 分隔。
        """
        assert len(predictions) == len(references)

        scores = []
        
        for pred, ref in zip(predictions, references):
            judgement_items = ref.split('、')
            all_hit = True
            
            for item in judgement_items:
                # 生成中文关键词的所有可能变体（原文 + 多种拼音格式）
                possible_variations = self._get_pinyin_variations(item)
                
                # 检查预测中是否包含了任何一种变体
                hit = any(var in pred for var in possible_variations)
                
                if not hit:
                    all_hit = False
                    break # 如果有一个关键词没匹配上，则当前样本判定为失败
            
            scores.append(all_hit)

        # 计算最终准确率
        if not scores:
            accuracy = 0.0
        else:
            accuracy = round(sum(scores) / len(scores), 4) * 100
            
        results = {'accuracy': accuracy}
        return results

