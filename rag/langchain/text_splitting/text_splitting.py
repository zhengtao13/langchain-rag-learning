"""
文本分割
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from typing import Any, Literal, cast

import pandas as pd
import tiktoken

from rag.langchain.chunk_text.typing import TextChunk
from rag.langchain.logger.progress import ProgressTicker

EncodedText = list[int]  # 编码后tokenId列表列表
DecodeFn = Callable[[EncodedText], str]  # 解码函数类型 tiktoken分词器规则： tokenId列表→文本
EncodeFn = Callable[[str], EncodedText]  # 编码函数类型 tiktoken分词器规则： 文本→tokenId列表
LengthFn = Callable[[str], int]  # 计算文本长度的函数类型

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tokenizer:
    """分词器数据类"""
    chunk_overlap: int
    tokens_per_chunk: int
    decode: DecodeFn  #DecodeFn定义为函数类型。作用：解藕，如果后续要更换编码解码逻辑，可以重新写不同的函数，直接将新的函数名传入这个参数即可
    encode: EncodeFn


class TextSplitter(ABC):
    """抽象文本分割类"""

    _chunk_size: int  # 分割块大小
    _chunk_overlap: int  # 重叠度
    _length_function: LengthFn
    _keep_separator: bool
    _add_start_index: bool
    _strip_whitespace: bool

    def __init__(
            self,
            # based on text-ada-002-embedding max input buffer length
            # https://platform.openai.com/docs/guides/embeddings/second-generation-models
            chunk_size: int = 500,
            chunk_overlap: int = 50,
            length_function: LengthFn = len,
            keep_separator: bool = False,
            add_start_index: bool = False,
            strip_whitespace: bool = True,
    ):
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._length_function = length_function
        self._keep_separator = keep_separator
        self._add_start_index = add_start_index
        self._strip_whitespace = strip_whitespace

    @abstractmethod
    def split_text(self, text: str | list[str]) -> Iterable[str]:
        """分割文本抽象方法"""


class NoopTextSplitter(TextSplitter):
    """无操作文本分割器"""

    def split_text(self, text: str | list[str]) -> Iterable[str]:
        # 输入单字符或list字符  最终输出都是列表str
        return [text] if isinstance(text, str) else text


def split_single_text_on_tokens(text: str, tokenizer: Tokenizer) -> list[str]:
    """使用分词器分割单条文本"""
    result = []
    input_ids = tokenizer.encode(text)

    start_idx = 0
    cur_idx = min(start_idx + tokenizer.tokens_per_chunk, len(input_ids))
    chunk_ids = input_ids[start_idx:cur_idx]

    while start_idx < len(input_ids):
        chunk_text = tokenizer.decode(list(chunk_ids))
        result.append(chunk_text)  # Append chunked text as string
        if cur_idx == len(input_ids):
            break
        start_idx += tokenizer.tokens_per_chunk - tokenizer.chunk_overlap
        cur_idx = min(start_idx + tokenizer.tokens_per_chunk, len(input_ids))
        chunk_ids = input_ids[start_idx:cur_idx]

    return result


def split_multiple_texts_on_tokens(
        texts: list[str], tokenizer: Tokenizer, tick: ProgressTicker
) -> list[TextChunk]:
    """使用分词器分割多条文本"""
    result = []
    mapped_ids = []

    for source_doc_idx, text in enumerate(texts):
        encoded = tokenizer.encode(text)
        if tick:
            tick(1)  # Track progress if tick callback is provided
        mapped_ids.append((source_doc_idx, encoded))

    input_ids = [
        (source_doc_idx, id) for source_doc_idx, ids in mapped_ids for id in ids
    ]

    start_idx = 0
    cur_idx = min(start_idx + tokenizer.tokens_per_chunk, len(input_ids))
    chunk_ids = input_ids[start_idx:cur_idx]

    while start_idx < len(input_ids):
        chunk_text = tokenizer.decode([id for _, id in chunk_ids])
        doc_indices = list({doc_idx for doc_idx, _ in chunk_ids})
        result.append(TextChunk(chunk_text, doc_indices, len(chunk_ids)))
        if cur_idx == len(input_ids):
            break
        start_idx += tokenizer.tokens_per_chunk - tokenizer.chunk_overlap
        cur_idx = min(start_idx + tokenizer.tokens_per_chunk, len(input_ids))
        chunk_ids = input_ids[start_idx:cur_idx]

    return result

# class TokenTextSplitter(TextSplitter):
#
#     _allowed_special: Literal["all"] | set[str] # 值可以是指定的all字符或者字符串合集
#     _disallowed_special: Literal["all"] | Collection[str]
#
#     def __init__(
#             self,
#             # cl100k_base 是 OpenAI 开发的一种分词（分词）编码模型，主要用于 GPT 系列模型（
#             # 如 GPT-3、GPT-4 等）的文本处理。它是目前 OpenAI 模型中最常用的编码方式之一
#             encoding_name: str = 'cl100k_base',
#             model_name: str | None = None,
#             allowed_special: Literal["all"] | set[str] | None = None,
#             disallowed_special: Literal["all"] | Collection[str] = "all",
#             **kwargs: Any,
#     ):
#         super().__init__(**kwargs)
#         # 获取合适的分词器
#         if model_name is not None:
#             try:
#                 # 优先根据model_name获取分词器
#                 enc = tiktoken.encoding_for_model(model_name)
#             except KeyError:
#                 logger.exception(
#                     "模型【 %s 】未找到，使用 %s", model_name, encoding_name
#                 )
#                 # 直接使用encoding_name获取分词器
#                 enc = tiktoken.get_encoding(encoding_name)
#         else:
#             # 直接使用encoding_name获取分词器
#             enc = tiktoken.get_encoding(encoding_name)
#         self._tokenizer = enc #定义_tokenizer属性
#         self._allowed_special = allowed_special or set()
#         self._disallowed_special = disallowed_special
#
#
#     # 将文本转换为模型可理解的整数序列的过程
#     def encode(self, text: str) -> list[int]:
#         return self._tokenizer.encode(
#             text,
#             allowed_special=self._allowed_special,
#             disallowed_special=self._disallowed_special,
#         )
#
#     # token数
#     def num_tokens(self, text: str) -> int:
#         """Return the number of tokens in a string."""
#         return len(self.encode(text))
#
#
#     def split_text(self, text: str | list[str]) -> list[str]:
#         """Split text method."""
#         if isinstance(text, list):
#             text = " ".join(text)
#         elif cast("bool", pd.isna(text)) or text == "":
#             return []
#         if not isinstance(text, str):
#             msg = f"Attempting to split a non-string value, actual is {type(text)}"
#             raise TypeError(msg)
#
#         tokenizer = Tokenizer(
#             chunk_overlap=self._chunk_overlap,
#             tokens_per_chunk=self._chunk_size,
#             decode=self._tokenizer.decode,
#             encode=lambda text: self.encode(text),
#         )
#
#         return split_single_text_on_tokens(text=text, tokenizer=tokenizer)
