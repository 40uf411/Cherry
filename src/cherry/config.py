from __future__ import annotations
from typing import Dict, List, Optional, Literal, Any, Union
from pydantic import BaseModel, Field, validator, root_validator

Kind = Literal["load", "process", "analyze", "visualize", "export"]
CachePolicy = Literal["auto", "off", "force"]

class Requires(BaseModel):
    spatial_dim: Optional[List[int]] = None           # allowed: [2], [3], or [2,3]
    binary: Optional[bool] = None                     # if True -> expects 0/1 mask
    labeled: Optional[bool] = None                    # if True -> expects integer labels
    channel_last: Optional[bool] = True               # enforce channel-last if channels exist

class SweepGrid(BaseModel):
    grid: Dict[str, List[Any]]

class SweepNamedSet(BaseModel):
    sets: List[Dict[str, Any]]                        # [{name: "...", params:{...}}, ...]

Sweep = Union[SweepGrid, SweepNamedSet]

class Node(BaseModel):
    id: str
    kind: Kind
    fn: str                                           # registry key
    inputs: List[str] = Field(default_factory=list)   # upstream artifact labels
    params: Dict[str, Any] = Field(default_factory=dict)
    requires: Optional[Requires] = None
    outputs: Dict[str, Literal["array","figure","table","json","path"]] = Field(default_factory=dict)
    cache: CachePolicy = "auto"
    seed: Optional[int] = None
    sweep: Optional[Sweep] = None

    @validator("id")
    def _id_ok(cls, v):
        if not v or any(c in v for c in " /\\"):
            raise ValueError("node.id must be non-empty and contain no spaces or slashes")
        return v

class Pipeline(BaseModel):
    name: str
    random_state: int = 42
    cache: CachePolicy = "auto"
    strict: bool = True
    outputs_dir: str = "runs"

class Config(BaseModel):
    pipeline: Pipeline
    inputs: Dict[str, Any] = Field(default_factory=dict)  # free vars usable in params via ${inputs.key}
    graph: List[Node]
    sweep: Optional[List[Dict[str, Any]]] = None          # legacy top-level sweep list

    @root_validator
    def _check_ids_unique(cls, values):
        nodes: List[Node] = values.get("graph") or []
        ids = [n.id for n in nodes]
        if len(ids) != len(set(ids)):
            dups = [i for i in ids if ids.count(i) > 1]
            raise ValueError(f"Duplicate node ids: {set(dups)}")
        return values
