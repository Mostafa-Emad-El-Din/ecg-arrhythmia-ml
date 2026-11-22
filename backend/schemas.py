from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat

from src.config import LENGTH

ModelName = Literal["svm", "rf", "xgb", "mlp", "cnn", "hybrid"]
Beat = Annotated[list[FiniteFloat], Field(min_length=LENGTH, max_length=LENGTH)]


class PredictionRequest(BaseModel):
    signal: Beat
    model_name: ModelName = "hybrid"
    denoise: bool = False
    include_saliency: bool = True


class CheckpointRequest(BaseModel):
    checkpoint_id: str = Field(pattern=r"^hybrid_retrained_[0-9]{8}T[0-9]{6}_[a-f0-9]{8}$")
