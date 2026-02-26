# 需求分析
from .models import ModelManager
from .config import config
import torch


class Analyzer:
    """需求分析模块"""

    def __init__(self):
        self.model_manager = ModelManager()

    def analyze(self, prompt: str) -> str:
        """
        执行需求分析
        输入: 用户原始需求
        输出: 结构化需求分析
        """
        # 获取模型
        model_dict = self.model_manager.get_analyzer()
        tokenizer = model_dict["tokenizer"]
        model = model_dict["model"]

        # 构造prompt
        messages = [{
            "role": "user",
            "content": f"""你是一个专业的软件需求分析师。请分析以下用户需求，提取：
            1. 核心功能点（用列表形式）
            2. 输入输出定义（数据类型、格式）
            3. 边界条件（异常情况、极限值）
            4. 依赖的外部库或API
            用户需求：{prompt}
            请用结构化格式输出，便于后续开发使用。"""
        }]

        # 应用对话模板
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # 编码
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        # 生成
        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids,
                max_new_tokens=512,
                temperature=config.analyzer_temperature,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        # 解码
        response = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )

        return response
