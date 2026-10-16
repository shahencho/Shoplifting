"""What every rule returns."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Hit:
    rule: str                       # intrusion / loitering / crowd / escalation
    t: float                        # when the rule fired (video time)
    since: float                    # when the condition started
    box: tuple                      # area to show / crop (pixels)
    keys: set[str]                  # cooldown keys: the engine skips the hit if any key is cooling down
    detail: str                     # one line for the console and the report
    tracks: list[int] = field(default_factory=list)
