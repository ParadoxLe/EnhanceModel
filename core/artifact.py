from dataclasses import dataclass, field
from typing import List, Optional, Dict

@dataclass
class Artifact:
    """协作过程中的共享工件"""
    prompt: str
    requirements: Optional[str] = None
    reasoning_candidates: List[str] = field(default_factory=list)
    reasoning_scores: List[float] = field(default_factory=list)
    selected_reasoning: Optional[str] = None
    code_candidates: List[str] = field(default_factory=list)
    code_scores: List[float] = field(default_factory=list)
    final_code: Optional[str] = None
    feedback: Optional[str] = None
    iteration: int = 0
    execution_results: Dict[str, str] = field(default_factory=dict)