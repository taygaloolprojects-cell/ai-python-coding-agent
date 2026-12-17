from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

load_dotenv()


class CodeChangePlan(BaseModel):
    file_path: str = Field(description="Target file path being analyzed")
    issue_summary: str = Field(description="Concise diagnosis of bugs, edge cases, or code smells")
    risk_level: Literal["low", "medium", "high"] = Field(
        description="Severity of defects or behavioral risks found"
    )
    improvements: list[str] = Field(description="Specific fixes and deterministic guardrails applied")
    patched_code: str = Field(description="Complete, valid, runnable Python code after applying fixes")
    suggested_tests: list[str] = Field(description="Key unit test cases to verify the behavior")


def check_syntax(code: str, filename: str = "<string>") -> tuple[bool, str]:
    try:
        ast.parse(code, filename=filename)
        return True, "Syntax valid (ast.parse passed)"
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"


def run_pytest(target_path: Path) -> tuple[int, str]:
    cmd = [sys.executable, "-m", "pytest", "-q"]
    if target_path.is_file():
        cmd.append(str(target_path.parent))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, output


def _strip_code_fences(code: str) -> str:
    fence = chr(96) * 3
    cleaned = code.strip()
    cleaned = re.sub(rf"^{fence}(?:python)?\s*\n", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(rf"\n{fence}\s*$", "", cleaned)
    return cleaned.strip()


def analyze_and_plan(source_code: str, file_path: str, instruction: str) -> CodeChangePlan:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env or your environment.")

    client = genai.Client(api_key=api_key)
    fence = chr(96) * 3

    prompt = f"""
You are a senior Python automation engineer.
Analyze the following Python file and produce a clean, well-typed, defensive fix.

Target file: {file_path}
Goal / Instruction: {instruction}

Rules:
- Preserve public function signatures unless a fix strictly requires updating them.
- Add clear type hints, input validation, and safe handling of missing keys/None/edge cases.
- Ensure `patched_code` is complete, valid Python with no markdown fences inside the string.

Source code:
{fence}python
{source_code}
{fence}
"""

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=CodeChangePlan,
                    temperature=0.2,
                ),
            )

            if response.parsed is not None and isinstance(response.parsed, CodeChangePlan):
                plan = response.parsed
            elif response.text:
                plan = CodeChangePlan.model_validate_json(response.text)
            else:
                raise RuntimeError("Empty response received from Gemini.")

            plan.patched_code = _strip_code_fences(plan.patched_code)
            return plan

        except errors.ServerError as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(2 * attempt)
                continue
            raise

    raise RuntimeError(f"Failed after retries: {last_err}")


def apply_patch(target_path: Path, patched_code: str) -> Path:
    ok, status = check_syntax(patched_code, filename=str(target_path))
    if not ok:
        raise ValueError(f"Refusing to write invalid patched code: {status}")

    backup_path = target_path.with_suffix(target_path.suffix + ".bak")
    shutil.copy2(target_path, backup_path)
    target_path.write_text(patched_code.rstrip() + "\n", encoding="utf-8")
    return backup_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Automated Python code auditor & refactoring agent using Gemini Structured Outputs."
    )
    parser.add_argument("file", help="Path to the Python file to inspect or patch")
    parser.add_argument(
        "--goal",
        default="Fix edge cases, add type hints and input validation, and keep behavior clean and idiomatic.",
        help="Refactoring or bug-fix objective",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the patched code to disk (creates a .bak backup first)",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run pytest after checking/applying changes",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only the structured JSON plan to stdout",
    )
    args = parser.parse_args()

    target_path = Path(args.file).resolve()
    if not target_path.exists():
        print(f"Error: File not found: {target_path}", file=sys.stderr)
        return 1

    original_code = target_path.read_text(encoding="utf-8")
    syntax_ok, syntax_msg = check_syntax(original_code, filename=str(target_path))

    plan = analyze_and_plan(
        source_code=original_code,
        file_path=str(target_path.name),
        instruction=args.goal,
    )

    backup_created: Path | None = None
    post_patch_syntax_ok, post_patch_syntax_msg = check_syntax(
        plan.patched_code, filename=str(target_path.name)
    )

    if args.apply:
        if not post_patch_syntax_ok:
            print(f"Error: Generated code failed syntax check: {post_patch_syntax_msg}", file=sys.stderr)
            return 1
        backup_created = apply_patch(target_path, plan.patched_code)

    test_result: dict[str, object] | None = None
    if args.run_tests:
        code, out = run_pytest(target_path)
        test_result = {"exit_code": code, "output": out}

    report = {
        "pre_check": {"syntax_valid": syntax_ok, "detail": syntax_msg},
        "post_patch_check": {"syntax_valid": post_patch_syntax_ok, "detail": post_patch_syntax_msg},
        "applied": bool(args.apply),
        "backup_file": str(backup_created) if backup_created else None,
        "plan": plan.model_dump(),
        "pytest": test_result,
    }

    if args.json_only:
        print(json.dumps(report, indent=2))
    else:
        print(f"File:        {plan.file_path}")
        print(f"Pre-check:   {syntax_msg}")
        print(f"Risk Level:  {plan.risk_level.upper()}")
        print(f"Diagnosis:   {plan.issue_summary}")
        print("\nImprovements:")
        for item in plan.improvements:
            print(f"  - {item}")
        print("\nSuggested Tests:")
        for test_case in plan.suggested_tests:
            print(f"  - {test_case}")
        if args.apply and backup_created:
            print(f"\nPatched:     {target_path} (backup saved at {backup_created.name})")
        else:
            print("\nDry run only (pass --apply to write changes to disk).")
        if test_result:
            print(f"\nPytest (exit {test_result['exit_code']}):\n{test_result['output']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())