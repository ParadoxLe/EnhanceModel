import torch
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig


class FalconAnalyzer:
    """阶段1：需求分析器 - tiiuae/falcon-mamba-7b"""

    def __init__(self, model_name="tiiuae/falcon-mamba-7b"):
        print(f"Loading Falcon analyzer from {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        # Falcon需要设置pad_token，优化padding配置
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # 避免生成时的警告

        # 加载模型，添加兼容参数解决新版transformers问题
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            # 关键：强制使用旧版eager注意力实现，避免DynamicCache
            _attn_implementation="eager"
        ).eval()

    def analyze(self, prompt: str, feedback: str = None) -> str:
        """执行需求分析，可接受反馈进行优化"""
        system_msg = "You are a professional software requirement analyst. Extract structured requirements from user input."

        if feedback:
            user_msg = f"""Original request: {prompt}

Previous analysis needs improvement:
{feedback}

Please provide a better requirements analysis covering:
1. Core functions (what the code should do)
2. Input/output specifications (data types, formats)
3. Edge cases and error conditions
4. Required libraries or dependencies

Output in clear sections."""
        else:
            user_msg = f"""Analyze the following request and output structured requirements:
{prompt}

Please cover:
1. Core functions
2. Input/output specifications
3. Edge cases
4. Required libraries"""

        # Falcon的对话格式
        full_prompt = f"{system_msg}\n\n{user_msg}\n\nRequirements:"

        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            padding=True  # 显式开启padding，提升兼容性
        ).to(self.model.device)

        # 配置生成参数，禁用缓存避免DynamicCache问题
        gen_config = GenerationConfig(
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=False,  # 核心：禁用缓存解决下标访问错误
            num_return_sequences=1,
            repetition_penalty=1.1  # 减少重复生成
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,  # 解包参数，兼容新版transformers
                generation_config=gen_config
            )

        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True  # 清理多余空格
        )
        return response.strip()
