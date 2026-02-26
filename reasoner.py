# 推理增强
from .models import ModelManager
from .config import config
import torch


class Reasoner:
    """代码生成模块（Step3-VL）"""

    def __init__(self):
        self.model_manager = ModelManager()

    def generate(self, requirements: str) -> str:
        """
        执行代码生成
        输入: 需求分析 + 推理规划
        输出: 最终代码
        """
        # 获取模型
        model_dict = self.model_manager.get_reasoner()
        tokenizer = model_dict["tokenizer"]
        model = model_dict["model"]

        # 构造prompt
        prompt = f"""
                你是一个专业的软件架构师，负责算法设计和规划。
                基于以下需求分析，请输出：
                1. 算法设计思路（选择什么算法，为什么）
                2. 伪代码/流程图
                3. 关键数据结构设计
                4. 异常处理策略
                5. 时间复杂度分析
                
                需求分析：
                {requirements}
                """
        messages = [{"role": "user", "content": prompt}]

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
                max_new_tokens=2048,
                temperature=config.generator_temperature,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        # 解码
        response = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )

        return response
