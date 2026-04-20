from __future__ import annotations

from pathlib import Path

p = Path("scalper/mt5_connector.py")
lines = p.read_text(encoding="utf-8").splitlines()

# Ensure we cache last known account info
for i, line in enumerate(lines):
    if line.strip() == "def __init__(self, settings: Settings) -> None:":
        for j in range(i, min(i + 30, len(lines))):
            if lines[j].strip() == "self._connected = False":
                indent = lines[j][: len(lines[j]) - len(lines[j].lstrip())]
                if not any("self._last_ai" in x for x in lines[i : i + 40]):
                    lines.insert(j + 1, f"{indent}self._last_ai = None  # last known account_info")
                break
        break

# Find account_info() method
start = None
for i, line in enumerate(lines):
    if line.lstrip().startswith("async def account_info("):
        start = i
        break
if start is None:
    raise SystemExit("account_info() not found")

end = len(lines)
for j in range(start + 1, len(lines)):
    if lines[j].startswith("async def ") or lines[j].startswith("def ") or lines[j].startswith("class "):
        end = j
        break

indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]

replacement = [
f"{indent}async def account_info(self) -> AccountInfo:",
f"{indent}    \"\"\"Returns account information (fail-soft on MT5 IPC drops).\"\"\"",
f"{indent}    ai = await asyncio.to_thread(mt5.account_info)",
f"{indent}    if ai is not None:",
f"{indent}        self._last_ai = ai",
f"{indent}        return ai",
f"{indent}",
f"{indent}    err = mt5.last_error()",
f"{indent}    log.warning('mt5_account_info_none', extra={{'event':'mt5_account_info_none','err':err}})",
f"{indent}",
f"{indent}    # Attempt one reconnect",
f"{indent}    try:",
f"{indent}        self._connected = False",
f"{indent}        await asyncio.to_thread(mt5.shutdown)",
f"{indent}    except Exception:",
f"{indent}        pass",
f"{indent}",
f"{indent}    try:",
f"{indent}        await self.connect_with_retry()",
f"{indent}        ai2 = await asyncio.to_thread(mt5.account_info)",
f"{indent}        if ai2 is not None:",
f"{indent}            self._last_ai = ai2",
f"{indent}            return ai2",
f"{indent}    except Exception as e:",
f"{indent}        log.warning('mt5_reconnect_failed', extra={{'event':'mt5_reconnect_failed','err':str(e)}})",
f"{indent}",
f"{indent}    if self._last_ai is not None:",
f"{indent}        return self._last_ai",
f"{indent}",
f"{indent}    raise RuntimeError(f\"mt5_account_info_none: {{err}}\")",
]

new_lines = lines[:start] + replacement + lines[end:]
p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
print("PATCHED:", p)
