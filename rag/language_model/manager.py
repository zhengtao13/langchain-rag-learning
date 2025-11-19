""""
from __future__ import annotations
这个导入语句通过「延迟解析类型注解」，解决了「类内部自引用注解」的时序问题，尤其适合在单例模式、自引用类型注解（如 Self）的场景中使用。

如果没有 from __future__ import annotations，Python 在解析这些注解时，ModelManager 类还没有完全定义完毕（处于「正在创建」的状态），
因此会报「未定义」错误。


"""
from __future__ import annotations


from typing import TYPE_CHECKING, Any, ClassVar, Literal
from typing_extensions import Self
from rag.language_model.factory import ModelFactory
from openai import OpenAI

OpenAIType = Literal["chat", "embedding"]


class ModelManager:
    """
    单例模式+工厂模式  对大模型客户端进行管理

    单例模式：
    1、通过ModelManager的chat_models/embedding_models字典集中缓存客户端实例，确保 “同名称、同类型” 的模型只创建一次（
    如get_or_create_openai_client逻辑），显著减少资源开销。
    2、ModelManager作为全局唯一的 “配置中枢”，所有客户端的注册、获取都经过它，确保同一模型（如"qwen-chat"）的配置（API 密钥、超时时间等）在全系统中唯一且一致。
    3、通过ModelManager的字典可以直接操作已创建的客户端实例，无需在各个业务模块中查找分散的实例。

    工厂模式：
    1、业务代码只需调用ModelFactory.create_openai_client(**kwargs)，无需关心OpenAI实例的具体参数和创建细节。
    创建逻辑的修改（如统一添加超时）只需改工厂方法，实现 “一处修改，处处生效”。
    2、符合 “开放 - 封闭原则”（对扩展开放，对修改关闭）。
    3、可以在工厂方法中集中处理创建阶段的共性逻辑和异常，简化业务代码
    """

    _instance: ClassVar[ModelManager | None] = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init_core_attributes() # 初始化核心属性
        return cls._instance

    def _init_core_attributes(self) -> None:
        """统一初始化核心属性，便于维护"""
        self.chat_models: dict[str, OpenAI] = {}
        self.embedding_models: dict[str, OpenAI] = {}
        self._initialized = True

    @classmethod
    def get_instance(cls) -> ModelManager:
        instance = cls.__new__(cls)
        # 【校验】确保属性已初始化（双重保险）
        if not hasattr(instance, "_initialized"):
            instance._init_core_attributes()
        return instance

    """
    # ------------------------------
    # 注册不同类型的客户端
    # ------------------------------
    """

    def register_openai_chat(self, name: str, **chat_kwargs: Any) -> OpenAI:
        """注册原生openAI客户端"""
        client = ModelFactory.create_openai_client(**chat_kwargs)
        self.chat_models[name] = client
        return client

    def register_openai_embedding(self, name: str, **kwargs: Any) -> OpenAI:
        """注册原生OpenAI嵌入客户端"""
        client = ModelFactory.create_openai_client(**kwargs)
        self.embedding_models[name] = client
        return client

    """
    # ------------------------------
    # 客户端管理方法
    # ------------------------------
    """

    def get_openai_client(self, name: str, type: OpenAIType) -> OpenAI:
        """根据名称获取客户端实例"""
        if type == "chat":
            if name not in self.chat_models:
                raise ValueError(f"未注册名为'{name}'的chat客户端")
            return self.chat_models[name]
        elif type == "embedding":
            if name not in self.embedding_models:
                raise ValueError(f"未注册名为'{name}'的embedding客户端")
            return self.embedding_models[name]

    def get_or_create_openai_client(self, name: str, type: OpenAIType, **kwargs: Any) -> OpenAI:
        """获取已注册的OpenAI客户端，不存在则创建"""
        if type == "chat":
            if name not in self.chat_models:
                return self.register_openai_chat(name, **kwargs)
            client = self.chat_models[name]
        elif type == "embedding":
            if name not in self.embedding_models:
                return self.register_openai_embedding(name, **kwargs)
            client = self.embedding_models[name]
        else:
            # 处理无效类型（理论上被Literal限制，但运行时仍可能出现）
            raise ValueError(f"type类型必须是chat或embedding，但得到'{type}'")

        return client
