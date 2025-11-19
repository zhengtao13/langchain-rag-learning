from unittest import mock
from unittest.mock import MagicMock, Mock

import pytest
import spacy
import tiktoken
import time

import rag.langchain.text_splitting.text_splitting
from rag.langchain.logger.progress import Progress
from rag.langchain.text_splitting.text_splitting import *


def test_noop_text_splitter_single_string():
    """测试输入单个字符串时，不分割直接返回"""
    splitter = NoopTextSplitter()
    text = "这是一段测试文本"
    result = list(splitter.split_text(text))
    print(result)


"""
    单条文本分割测试【tiktoken分词器】
"""


def test_token_text_splitter():
    # 1. 初始化tiktoken编码器（使用和实际代码一致的编码方式）
    encoding = tiktoken.get_encoding("cl100k_base")  # GPT系列常用编码

    # 2. 定义符合EncodeFn和DecodeFn的具体实现
    def _test_encode(text: str) -> list[int]:
        # 使用tiktoken编码，忽略特殊字符处理（测试用）
        return encoding.encode(text, allowed_special=set(), disallowed_special="all")

    def _test_decode(tokens: list[int]) -> str:
        # 使用tiktoken解码
        return encoding.decode(tokens)

    tokenizer = Tokenizer(
        chunk_overlap=10,
        tokens_per_chunk=30,
        encode=_test_encode,
        decode=_test_decode
    )

    text = ("党中央、国务院高度重视成品油流通管理工作。2025年1月印发的《国务院办公厅关于推动成品油流通高质量发展的意见》（国办发〔2025〕5号，"
            "以下简称国办5号文）从完善管理制度、加强协同监管、促进转型发展等方面做出系列部署，推动成品油流通高质量发展。为进一步贯彻落实国办"
            "5号文精神，规范国内成品油市场秩序，引导行业健康有序发展，商务部出台了《办法》。")
    chunks = split_single_text_on_tokens(text, tokenizer)
    print(chunks)


"""
    单条文本分割测试【spaCy分词器】
"""


def test_token_text_splitter_with_spacy():
    start_time = time.perf_counter()

    # 1. 加载spaCy中文模型   支持模型可见：(https://spacy.io/models/)
    nlp = spacy.load("zh_core_web_sm")

    nlp.disable_pipe("parser")
    nlp.enable_pipe("senter") # senter是 spaCy 专门为轻量句子分割设计的组件，它的定位就是 “跳过句法解析，直接完成句子分割”

    # 2. 维护一个简单的词汇表（token到ID的映射），用于将spaCy的token转为整数
    # （实际场景可能需要预先训练词汇表，测试时简单动态生成即可）
    vocab = {}
    next_id = 0

    # 3. 定义符合 EncodeFn 约束的编码函数（文本 -> token ID列表）
    def spacy_encode(text: str) -> list[int]:
        nonlocal next_id  # 允许修改外部变量next_id
        doc = nlp(text)
        token_ids = []
        for token in doc:
            # 忽略空格类token（可选，根据需求调整）
            if token.is_space:
                continue
            # 动态添加新token到词汇表
            if token.text not in vocab:
                vocab[token.text] = next_id
                next_id += 1
            token_ids.append(vocab[token.text])
        return token_ids

    # 4. 定义符合 DecodeFn 约束的解码函数（token ID列表 -> 文本）
    def spacy_decode(token_ids: list[int]) -> str:
        # 先创建ID到token的反向映射
        id_to_token = {v: k for k, v in vocab.items()}
        # 将ID列表转换为token文本，再拼接（用空格分隔，可根据需要调整）
        tokens = [id_to_token.get(id, "") for id in token_ids]
        return "".join(tokens)  # 中文通常不需要空格分隔，直接拼接

    # 5. 创建Tokenizer实例，传入spaCy版本的编码/解码函数
    tokenizer = Tokenizer(
        chunk_overlap=10,  # 重叠2个token（spaCy的token粒度比tiktoken细，可适当减小）
        tokens_per_chunk=50,  # 每个块最多5个token（同理，粒度细，数值可减小）
        encode=spacy_encode,
        decode=spacy_decode
    )
    # 6. 测试文本
    text = (
        "报告指出，哥伦比亚认识到国际贸易在促进经济和社会发展方面的重要作用，特别是缩小社会和性别差距，减少不平等和贫困方面。为此，哥伦比亚在审议期内致力于实施包容性和可持续的经济与贸易政策。此外，自2018年上次贸易政策审议以来，哥伦比亚的主要国家政策目标之一是从以矿产和能源产品出口为主的资源依赖型经济，向以创新、科技和服务贸易为基础的知识型经济转型。因此，哥伦比亚十分重视完善质量政策和知识产权制度。为鼓励行业多元化，该国于2023年推出了再工业化政策，明确了包括“公正能源转型（TEJ）”在内的战略行业，旨在逐步采用可持续能源并确保能源主权。为进一步推动结构性变革，哥伦比亚于2024年与私营银行签署了一项信贷协议，旨在增加对五个重点行业（农业、制造业与能源转型、旅游业、住房与基础设施、大众经济）的融资。"

        "自2018年以来，哥伦比亚货物和服务的进出口占GDP的比重一直在35%至40%之间（2020年、2022年除外）。由于石油等产品的国际价格上涨，该国国际贸易占GDP的比重出现波动。受运输业和旅游业的变化以及2023年、2024年的经济放缓影响，整体贸易呈现下降趋势。"

        "尽管哥伦比亚政府致力于推动出口多元化，但出口仍高度集中在矿产和能源产品（宝石、贵金属、煤炭、石油及石油制品），在审议期内占出口总额的60%以上；其次是农产品（咖啡、香蕉、花卉），2023年占农产品出口的64.7%。该国进口也尚未实现多元化，有关部门表示，约50%的进口为中间产品和投入品，主要用于工业生产。哥伦比亚的贸易对象主要是美国、中国和欧盟。2022年的最新数据显示，哥伦比亚在贸易链中的整合程度仍不高。"

        "哥伦比亚于2018年批准了《贸易便利化协定》，并于2022年通报已100%履行其承诺。根据该协定和国家物流政策，哥伦比亚制定了简化海关程序的指导方针，并将对海关法规进行修改，修改将随着海关及相关计算机系统的更新而逐步实施，其主要目的是通过更高效的边境管控来缩短时间、降低成本并防止走私。尽管已实施的措施有助于降低运营成本，但根据联合国亚洲及太平洋经济社会委员会（ESCAP）和世界银行的估计，2022年哥伦比亚的贸易成本仍是全球最大经济体的1.4倍，这在很大程度上是由于基础设施和物流服务状况不佳、监管过度以及政府机构间职能重叠所致。"

        "哥伦比亚是中等偏上收入经济体，2018至2024年期间的经济表现喜忧参半。在受内外冲击出现收缩后，该国经济于2022年实现10.8%的显著增长，2023年增速放缓至0.7%。2024年哥伦比亚的GDP增长预期为1.7%。尽管2024年人均GDP达到7943美元（2018年为6925美元），且哥伦比亚实施了旨在减少货币贫困的公共政策，但贫困率仍相对较高，2023年为33%（2018年为35.5%），收入分配也未得到改善（2023年基尼系数为0.54）。")

    chunks = split_single_text_on_tokens(text, tokenizer)

    for i, chunk in enumerate(chunks, 1):
        print(f"分割语句【{i}】: {chunk}")
        print(f"长度: {len(chunk)} 字符")
        print("-" * 50)
    end_time = time.perf_counter()
    total_time = end_time - start_time

    print(f"分割完成，共得到 {len(chunks)} 个文本块")
    print(f"整个过程耗时: {total_time:.2f} 秒")


def test_split_multiple_texts_on_tokens():
    text = ["党中央、国务院高度重视成品油流通管理工作。2025年1月印发的《国务院办公厅关于推动成品油流通高质量发展的意见》（国办发〔2025〕5号，"
            "以下简称国办5号文）从完善管理制度、加强协同监管、促进转型发展等方面做出系列部署，推动成品油流通高质量发展。为进一步贯彻落实国办"
            "5号文精神，规范国内成品油市场秩序，引导行业健康有序发展，商务部出台了《办法》。",
            "党中央、国务院高度重视成品油流通管理工作。2025年1月印发的《国务院办公厅关于推动成品油流通高质量发展的意见》（国办发〔2025〕5号，"
            "以下简称国办5号文）从完善管理制度、加强协同监管、促进转型发展等方面做出系列部署，推动成品油流通高质量发展。为进一步贯彻落实国办"
            "5号文精神，规范国内成品油市场秩序，引导行业健康有序发展，商务部出台了《办法》。",
            "党中央、国务院高度重视成品油流通管理工作。2025年1月印发的《国务院办公厅关于推动成品油流通高质量发展的意见》（国办发〔2025〕5号，"
            "以下简称国办5号文）从完善管理制度、加强协同监管、促进转型发展等方面做出系列部署，推动成品油流通高质量发展。为进一步贯彻落实国办"
            "5号文精神，规范国内成品油市场秩序，引导行业健康有序发展，商务部出台了《办法》。"]
    # 1. 初始化tiktoken编码器（使用和实际代码一致的编码方式）
    encoding = tiktoken.get_encoding("cl100k_base")  # GPT系列常用编码

    # 2. 定义符合EncodeFn和DecodeFn的具体实现
    def _test_encode(text: str) -> list[int]:
        # 使用tiktoken编码，忽略特殊字符处理（测试用）
        return encoding.encode(text, allowed_special=set(), disallowed_special="all")

    def _test_decode(tokens: list[int]) -> str:
        # 使用tiktoken解码
        return encoding.decode(tokens)

    tokenizer = Tokenizer(
        chunk_overlap=10,
        tokens_per_chunk=30,
        encode=_test_encode,
        decode=_test_decode
    )

    def print_progress(progress: Progress):
        print(f"{progress.description}: {progress.completed_items}/{progress.total_items}")

    result = split_multiple_texts_on_tokens(text, tokenizer, ProgressTicker(
        callback=print_progress,
        num_total=len(text),
        description="文本分割处理"
    ))

    print(result)
