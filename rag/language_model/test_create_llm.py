import os
from rag.language_model.manager import ModelManager


def test_create2():
    template_path = "../prompts/build_entities_relationships.txt"
    try:
        # 检查文件是否存在
        if not os.path.exists(template_path):
            raise FileNotFoundError(f"提示词模板文件不存在: {template_path}")

        # 读取文件内容作为system提示词
        with open(template_path, 'r', encoding='utf-8') as f:
            system_prompt = f.read().strip()

        if not system_prompt:
            raise ValueError("提示词模板文件内容为空")

        print(system_prompt)

        manager = ModelManager.get_instance()

        client = manager.register_openai_chat(
            name="qwen-plus",
            api_key="sk-12c83530db754bc090e99749b607fbd4",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )

        completion = client.chat.completions.create(
            # 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
            model="qwen-plus",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "你是谁？"},
            ],
            # Qwen3模型通过enable_thinking参数控制思考过程（开源版默认True，商业版默认False）
            # 使用Qwen3开源版模型时，若未启用流式输出，请将下行取消注释，否则会报错
            extra_body={"enable_thinking": False},
        )
        print(completion.model_dump_json())

    except Exception as e:
        print(f"读取提示词模板失败: {str(e)}")
        return  # 读取失败时终止执行


def test_create():
    manager = ModelManager.get_instance()

    client = manager.register_openai_chat(
        name="qwen-plus",
        api_key="sk-12c83530db754bc090e99749b607fbd4",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    completion = client.chat.completions.create(
        # 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
        model="qwen-plus",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "你是谁？"},
        ],
        # Qwen3模型通过enable_thinking参数控制思考过程（开源版默认True，商业版默认False）
        # 使用Qwen3开源版模型时，若未启用流式输出，请将下行取消注释，否则会报错
        extra_body={"enable_thinking": False},
    )
    print(completion.model_dump_json())
