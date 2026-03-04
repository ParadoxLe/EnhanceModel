import torch
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import AutoTokenizer, AutoModelForCausalLM


class CodeGeeX4Generator:
    """阶段3：代码生成器 - CodeGeeX4-All-9B"""

    def __init__(self, model_name="zai-org/codegeex4-all-9b"):
        print(f"Loading CodeGeeX4 from {model_name}...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        ).to("cuda").eval()
        print("CodeGeeX4 loaded!")

    def generate(self, requirements: str, reasoning: str, feedback: str = None) -> str:
        """生成代码，可接受反馈优化"""
        if feedback:
            prompt = f"""# Requirements
{requirements}

# Solution Design
{reasoning}

# Previous Code Issues
{feedback}

Please generate IMPROVED code that fixes the issues above.
Requirements:
- Complete, runnable code
- Include necessary imports
- Add comments for key logic
- Handle edge cases and errors

Code:"""
        else:
            prompt = f"""# Requirements
{requirements}

# Solution Design
{reasoning}

Please generate complete, runnable code based on the above design.
Requirements:
- Complete, runnable code
- Include necessary imports
- Add comments for key logic
- Handle edge cases

Code:"""

        messages = [{"role": "user", "content": prompt}]

        inputs = self.tokenizer.apply_chat_template(messages,
                                                    add_generation_prompt=True,
                                                    tokenize=True,
                                                    return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=1024,
                temperature=0.2,
                top_p=0.95,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        response = self.tokenizer.decode(
            outputs[0][len(inputs[0]):],
            skip_special_tokens=True
        )
        return response.strip()

    def generate_multiple(self, requirements: str, reasoning: str, n: int = 2) -> list:
        """生成多个代码变体（用于多方案探索）"""
        codes = []
        for i in range(n):
            # 轻微变化temperature产生不同变体
            temp = 0.2 + i * 0.1
            messages = [{"role": "user", "content": f"""# Requirements
{requirements}

# Solution Design
{reasoning}

Generate version {i + 1} of the code. Make it complete and runnable."""}]

            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = self.tokenizer([text], tokenize=True, return_tensors="pt").to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    inputs.input_ids,
                    max_new_tokens=1024,
                    temperature=temp,
                    do_sample=True,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            code = self.tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True
            )
            codes.append(code.strip())

        return codes
