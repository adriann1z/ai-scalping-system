from pathlib import Path

p = Path("scalper/mt5_connector.py")
lines = p.read_text(encoding="utf-8").splitlines()

out = []
i = 0
while i < len(lines):
    line = lines[i]
    if line.strip() == "ok = await asyncio.to_thread(" and i + 1 < len(lines) and "mt5.initialize" in lines[i + 1]:
        indent = line[: len(line) - len(line.lstrip())]
        out.append(f"{indent}ok = await asyncio.to_thread(")
        out.append(f"{indent}    lambda: mt5.initialize(")
        out.append(f"{indent}        path=self._s.mt5_path or \"\",")
        out.append(f"{indent}        login=int(self._s.mt5_login or 0),")
        out.append(f"{indent}        password=self._s.mt5_password or \"\",")
        out.append(f"{indent}        server=self._s.mt5_server,")
        out.append(f"{indent}        timeout=int(self._s.mt5_timeout_ms),")
        out.append(f"{indent}    ),")
        out.append(f"{indent})")
        # skip original to_thread(...) block
        i += 1
        depth = 1
        while i < len(lines) and depth > 0:
            depth += lines[i].count("(")
            depth -= lines[i].count(")")
            i += 1
        continue

    out.append(line)
    i += 1

p.write_text("\n".join(out) + "\n", encoding="utf-8")
print("PATCHED", p)
