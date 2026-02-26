import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging
from EnhanceModel.config import config


class ModelManager:
    """统一管理所有本地模型，避免重复加载"""

    _instance = None
    _models = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_analyzer(self):
        """获取或加载分析模型"""
        if "analyzer" not in self._models:
            logging.info("Loading analyzer model...")
            self._models["analyzer"] = self._load_model(config.analyzer_model)
        return self._models["analyzer"]

    def get_reasoner(self):
        """获取或加载生成模型"""
        if "reasoner" not in self._models:
            logging.info("Loading reasoner model...")
            self._models["reasoner"] = self._load_model(config.reasoner_model)
        return self._models["reasoner"]

    def get_generator(self):
        """获取或加载生成模型"""
        if "generator" not in self._models:
            logging.info("Loading generator model...")
            self._models["generator"] = self._load_model(config.generator_model)
        return self._models["generator"]

    def _load_model(self, model_name):
        """加载模型的基础方法"""
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        dtype = torch.bfloat16 if config.torch_dtype == "bfloat16" else torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True
        ).eval()

        return {"tokenizer": tokenizer, "model": model}

    def clear(self):
        """清理模型，释放显存"""
        self._models.clear()
        torch.cuda.empty_cache()
