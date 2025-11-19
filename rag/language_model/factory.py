from collections.abc import Callable
from typing import Any, ClassVar
from openai import OpenAI


class ModelFactory:

    @classmethod
    def create_openai_client(cls, **kwargs: Any) -> OpenAI:
        """openAI客户端/兼容openAi"""
        return OpenAI(**kwargs)

    @classmethod
    def create_hunyuan_client(cls, **kwargs: Any):
        print("后续扩展模型")
