from pydantic import BaseModel, Field, model_validator

class LanguageModelConfig(BaseModel):

    api_key: str | None = Field(default="")

    api_base: str | None = Field(default="")

    model_name: str | None = Field(default="")


class EmbeddingModelConfig(BaseModel):

    api_key: str | None = Field(default="")

    api_base: str | None = Field(default="")

    model_name: str | None = Field(default="")