# models/qwen_reasoner.py
import torch
import re
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import AutoTokenizer, AutoModelForCausalLM


class QwenReasoner:
    """阶段2：推理规划器 - Qwen2.5-7B-Instruct"""

    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct"):
        print(f"Loading Qwen reasoner from {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        ).eval()
        print("Qwen reasoner loaded!")

    def reason(self, requirements: str, feedback: str = None, n_candidates: int = 2) -> list:
        """生成多个推理方案"""
        if feedback:
            messages = [
                {"role": "system",
                 "content": "You are a software architect. Generate multiple diverse solutions based on requirements and feedback."},
                {"role": "user", "content": f"""Requirements:
{requirements}

Previous solutions need improvement:
{feedback}

Please generate {n_candidates} DIFFERENT solution approaches. 
For EACH approach, provide:
1. Algorithm design (explain the chosen algorithm)
2. Key data structures
3. Step-by-step pseudocode
4. Time and space complexity

Make the approaches truly different (e.g., iterative vs recursive, different algorithms)."""}
            ]
        else:
            messages = [
                {"role": "system", "content": "You are a software architect. Generate multiple diverse solutions."},
                {"role": "user", "content": f"""Based on these requirements:
{requirements}

Please generate {n_candidates} DIFFERENT solution approaches.
For EACH approach, provide:
1. Algorithm design
2. Key data structures
3. Step-by-step pseudocode
4. Time and space complexity

Number each approach clearly as Approach 1, Approach 2, etc."""}
            ]

        # Qwen使用chat模板
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer([text], return_tensors="pt", truncation=True, max_length=3072).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_new_tokens=1024,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )

        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )

        # 分割多个方案
        candidates = self._split_candidates(response, n_candidates)
        return candidates

    def _split_candidates(self, content: str, n: int) -> list:
        """将返回内容分割成多个候选方案"""
        # 尝试按"Approach X"或数字分割
        parts = re.split(r'(?:Approach|方案)[\s]*\d+[:：]|\n\d+\.', content)
        candidates = [p.strip() for p in parts if p.strip()]

        # 如果分割不够，智能补足
        while len(candidates) < n:
            if candidates:
                candidates.append(candidates[-1])
            else:
                candidates = [content] * n
                break
        return candidates[:n]

    def select_best_reasoning(self, candidates: list, requirements: str) -> tuple:
        """选择最佳推理方案（基于简单规则）"""
        scores = []
        for cand in candidates:
            score = 0
            cand_lower = cand.lower()
            # 检查是否包含关键要素
            if "algorithm" in cand_lower or "算法" in cand_lower:
                score += 2
            if "data structure" in cand_lower or "数据结构" in cand_lower:
                score += 2
            if "pseudocode" in cand_lower or "伪代码" in cand_lower:
                score += 2
            if "complexity" in cand_lower or "复杂度" in cand_lower:
                score += 2
            # 长度适中（不是太短也不是太长）
            if 200 < len(cand) < 1500:
                score += 1
            scores.append(score)

        if not scores:
            return (candidates[0] if candidates else "", 0)

        best_idx = scores.index(max(scores))
        return (candidates[best_idx], max(scores))