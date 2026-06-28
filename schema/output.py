from pydantic import BaseModel
from typing import Literal, Optional

class OutputFormat(BaseModel):
    step: Literal["think", "action", "output"]
    content: str
    tool: Optional[str] = None
    tool_input: Optional[dict] = None