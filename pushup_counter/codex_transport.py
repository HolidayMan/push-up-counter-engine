"""Run an image judge through a signed-in local Codex CLI for development tests."""
import base64
import json
import subprocess
import tempfile
from pathlib import Path


def codex_transport(payload: dict, timeout_s: float) -> dict:
    with tempfile.TemporaryDirectory(prefix="pushup-judge-") as directory:
        root = Path(directory)
        schema = root / "schema.json"
        answer = root / "verdict.json"
        schema.write_text(json.dumps(payload["text"]["format"]["schema"]))
        cmd = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
               "--sandbox", "read-only", "--disable", "shell_tool", "--disable", "unified_exec",
               "-c", 'web_search="disabled"', "--model", payload["model"], "--cd", str(root),
               "--json", "--output-schema", str(schema), "-o", str(answer)]
        prompt = [payload["instructions"]]
        for message in payload["input"]:
            for part in message["content"]:
                if part["type"] == "input_text":
                    prompt.append(part["text"])
                elif part["type"] == "input_image":
                    header, data = part["image_url"].split(",", 1)
                    if header != "data:image/jpeg;base64":
                        raise ValueError("Expected a JPEG contact sheet")
                    sheet = root / f"sheet-{len(cmd)}.jpg"
                    sheet.write_bytes(base64.b64decode(data, validate=True))
                    cmd.extend(["-i", str(sheet)])
                else:
                    raise ValueError("Unknown input to the image judge")
        cmd.append("-")
        try:
            proc = subprocess.run(cmd, input="\n\n".join(prompt), capture_output=True,
                                  cwd=root, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("The Codex image judge timed out") from exc
        events = []
        for line in proc.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if proc.returncode or not answer.exists():
            error = next((e.get("message") for e in reversed(events)
                          if e.get("type") == "error" and isinstance(e.get("message"), str)), None)
            raise RuntimeError(f"Codex image judge failed: {str(error or 'no verdict')[:240]}")
        usage = next((e["usage"] for e in reversed(events) if e.get("type") == "turn.completed"), {})
        return {"status": "completed", "usage": usage, "output": [
            {"type": "message", "content": [{"type": "output_text", "text": answer.read_text()}]}
        ]}
