"""Contracts shared by the EDA API, worker and saved dashboards."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str = Field(min_length=1, max_length=300)
    operator: Literal["eq", "ne", "contains", "gt", "ge", "lt", "le", "missing", "present", "in_ids"]
    value: str = Field(default="", max_length=1200)


class Scope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filters: list[Filter] = Field(default_factory=list, max_length=12)
    target: str = Field(default="", max_length=300)


class ChartSpec(Scope):
    chart: str = Field(min_length=1, max_length=60)
    columns: dict[str, str] = Field(default_factory=dict, max_length=16)
    features: list[str] = Field(default_factory=list, max_length=18)
    bins: int = Field(default=28, ge=5, le=100)
    period: int = Field(default=14, ge=2, le=252)
    lag: int = Field(default=1, ge=1, le=120)
    annual_periods: int = Field(default=252, ge=1, le=100000)
    deviation: float = Field(default=2, gt=0, le=10)
    contamination: float = Field(default=0.05, ge=0.001, le=0.35)
    threshold: float = Field(default=1.5, gt=0, le=20)
    frequency: Literal["native", "h", "D", "W", "MS", "QS", "YS"] = "native"
    normalization: Literal["none", "percent"] = "none"
    sort: Literal["value_desc", "value_asc", "label_asc"] = "value_desc"
    date_format: str = Field(default="", max_length=80)
    aggregation: Literal["count", "sum", "mean", "median", "min", "max", "first", "last"] = "count"
    method: str = Field(default="", max_length=50)
    alpha: float = Field(default=0.05, gt=0, lt=0.5)
    title: str = Field(default="", max_length=120)
    xlabel: str = Field(default="", max_length=120)
    ylabel: str = Field(default="", max_length=120)
    log_x: bool = False
    log_y: bool = False
    trend: bool = False
    legend: Literal["bottom", "right", "hide"] = "bottom"
    palette: Literal["studio", "ocean", "ember"] = "studio"


class BoardChart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=64)
    config: ChartSpec
    width: Literal["half", "full"] = "half"
    height: int = Field(default=350, ge=260, le=700)


class Dashboard(Scope):
    name: str = Field(min_length=1, max_length=120)
    version: str
    charts: list[BoardChart] = Field(max_length=12)

    def report_charts(self):
        for chart in self.charts:
            config = chart.config
            merged = list(dict.fromkeys(tuple(item.model_dump().items()) for item in [*config.filters, *self.filters]))
            yield ChartSpec.model_validate(
                {
                    **config.model_dump(),
                    "filters": [dict(item) for item in merged],
                    "target": self.target or config.target,
                }
            )


class ModelChart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chart: str
    run: str
    comparisons: list[str] = Field(default_factory=list, max_length=5)
    metric: str = Field(default="", max_length=80)
    feature: str = Field(default="", max_length=300)
    group: str = Field(default="", max_length=100)
    label: int = Field(default=0, ge=0, le=29)
    explanation: str = Field(default="", max_length=40)
    parameter: str = Field(default="", max_length=100)
    values: list[float] = Field(default_factory=list, max_length=8)
