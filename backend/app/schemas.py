from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Task = Literal["binary", "multiclass", "regression", "clustering"]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    version: str
    task: Task
    target: str | None = None
    features: list[str] = Field(min_length=1, max_length=120)
    categorical: list[str] = Field(default_factory=list)
    algorithm: str
    params: dict[str, Any] = Field(default_factory=dict)
    preprocessing: dict[str, str] = Field(default_factory=dict)
    validation: Literal["holdout", "stratified", "kfold", "stratified_kfold", "group", "time"] = "holdout"
    test_size: float = Field(default=0.25, ge=0.1, le=0.5)
    folds: int = Field(default=5, ge=2, le=10)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    group: str | None = None
    time: str | None = None
    reduction: Literal["pca", "tsne", "umap"] = "pca"
    dimensions: Literal[2, 3] = 2


class Edit(BaseModel):
    kind: str
    column: str | None = None
    value: Any = None
    match: Any = None
    operator: str = "eq"


class Preparation(BaseModel):
    operations: list[Edit] = Field(min_length=1, max_length=25)


class Ablation(BaseModel):
    baseline: str
    name: str = Field(min_length=1, max_length=120)
    factor: Literal["imputer", "scaler", "encoder", "selection", "polynomial", "features", "algorithm", "parameter"]
    value: Any
    parameter: str | None = None


class Study(BaseModel):
    baseline: str
    metric: str
    search: dict[str, list[Any]] = Field(min_length=1, max_length=8)
    trials: int = Field(default=8, ge=1, le=30)
    timeout: int = Field(default=90, ge=1, le=600)


class Explanation(BaseModel):
    experiment: str
    samples: int = Field(default=12, ge=1, le=30)
    sample_id: int | None = None


class Label(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    notes: str = Field(default="", max_length=4000)
    tags: list[str] = Field(default_factory=list, max_length=15)
