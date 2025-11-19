from collections.abc import Iterable


def split_text(text: str | list[str]) -> Iterable[str]:
    return [text] if isinstance(text, str) else text


test = split_text('1')
print(test)
