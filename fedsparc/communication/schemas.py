from typing import Optional
from pydantic import BaseModel

class Register(BaseModel):
    name: str; role: str = "lab"; arch: str = ""; hw: str = ""
class ServerConfig(BaseModel):
    C: int; d: int; anchor_hash: str; class_hash: str; version: str = "v1"
class Retract(BaseModel):
    lab: str
class Vote(BaseModel):
    farm: str; lab: str; weight: float; retract: bool
class Demand(BaseModel):
    farm: str; pi: list
