from __future__ import annotations

from pathlib import Path

p = Path("config.py")
lines = p.read_text(encoding="utf-8").splitlines()

# 1) Ensure `timezone` is available (either in a from datetime import ... line or as its own import)
dt_idx = None
for i, line in enumerate(lines):
    if line.strip().startswith("from datetime import "):
        dt_idx = i
        if "timezone" not in line:
            lines[i] = line.rstrip() + ", timezone"
        break
if dt_idx is None:
    # Insert a standalone import near the top (after __future__ if present)
    insert_at = 0
    for i, line in enumerate(lines[:10]):
        if line.strip().startswith("from __future__ import"):
            insert_at = i + 1
    lines.insert(insert_at, "from datetime import timezone")

# 2) Find and replace within_session by line scanning
start = None
for i, line in enumerate(lines):
    if line.lstrip().startswith("def within_session("):
        start = i
        break
if start is None:
    raise SystemExit("within_session() definition not found in config.py")

# Find end: next top-level def/class (no indentation) after start
end = len(lines)
for j in range(start + 1, len(lines)):
    if lines[j].startswith("def ") or lines[j].startswith("class "):
        end = j
        break

replacement = [
"def within_session(now: datetime, start: object, end: object) -> bool:",
"    \"\"\"Returns True if now is within [start, end) in UTC.",
"",
"    start/end can be either:",
"      - str 'HH:MM'",
"      - datetime.time",
"    \"\"\"",
"    if now.tzinfo is None:",
"        now_utc = now.replace(tzinfo=timezone.utc)",
"    else:",
"        now_utc = now.astimezone(timezone.utc)",
"",
"    def _to_hm(v: object) -> tuple[int, int]:",
"        if hasattr(v, 'hour') and hasattr(v, 'minute'):",
"            return int(getattr(v, 'hour')), int(getattr(v, 'minute'))",
"        s = str(v)",
"        parts = s.split(':')",
"        if len(parts) < 2:",
"            raise ValueError(f'Invalid session time: {v!r}')",
"        return int(parts[0]), int(parts[1])",
"",
"    sh, sm = _to_hm(start)",
"    eh, em = _to_hm(end)",
"",
"    now_min = now_utc.hour * 60 + now_utc.minute",
"    start_min = sh * 60 + sm",
"    end_min = eh * 60 + em",
"",
"    if start_min <= end_min:",
"        return start_min <= now_min < end_min",
"    return now_min >= start_min or now_min < end_min",
]

new_lines = lines[:start] + replacement + lines[end:]
p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
print("PATCHED within_session in", p, "lines", start+1, "to", end)
