from typing import Optional
from pydantic import BaseModel

class Register(BaseModel):
    name: str; role: str = "lab"; arch: str = ""; hw: str = ""
class ServerConfig(BaseModel):
    C: int; d: int; anchor_hash: str; class_hash: str; version: str = "v1"
class FedStart(BaseModel):
    run: str; labs: list[str]; archs: list[str]; rounds: int; local_epochs: int = 1; lr: float = 1e-3; lr_final: float = 3e-4; weighting: str = "photos"; restart: bool = False
class Retract(BaseModel):
    lab: str
class Vote(BaseModel):
    farm: str; lab: str; weight: float; retract: bool
class Demand(BaseModel):
    farm: str; pi: list
