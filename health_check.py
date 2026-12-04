"""
Pre-flight health checks for the RAG application.

Usage:
    python health_check.py
    python health_check.py --skip-llm
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass

from huggingface_hub import InferenceClient

from src.config import (
    CHROMA_PERSIST_DIRECTORY,
    HUGGINGFACE_API_KEY,
    HUGGINGFACE_MODEL,
)
from src.vectorstore import repair_chroma_directory


@dataclass
class CheckResult:
    name: str
    status: str  # pass, fail, or skip
    detail: str

    @property
    def ok(self) -> bool:
        return self.status != "fail"


def check_env(require_key: bool) -> CheckResult:
    if HUGGINGFACE_API_KEY:
        return CheckResult(
            name="Environment",
            status="pass",
            detail="HUGGINGFACE_API_KEY or HF_TOKEN is set.",
        )
    if require_key:
        return CheckResult(
            name="Environment",
            status="fail",
            detail="HUGGINGFACE_API_KEY is missing. Copy .env.example to .env and set it.",
        )
    return CheckResult(
        name="Environment",
        status="skip",
        detail="HUGGINGFACE_API_KEY is not set. Generation was not checked.",
    )


def check_chroma() -> CheckResult:
    try:
        probe = (
            "from chromadb import PersistentClient; "
            f"c=PersistentClient(path={CHROMA_PERSIST_DIRECTORY!r}); "
            "print(len(c.list_collections()))"
        )
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        completed = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            env=env,
        )
        if completed.returncode != 0:
            raw_detail = completed.stderr.strip() or completed.stdout.strip() or "Unknown error."
            detail = raw_detail.splitlines()[0]
            return CheckResult(
                name="ChromaDB",
                status="fail",
                detail=f"Failed to open ChromaDB: {detail}",
            )
        collections_count = completed.stdout.strip() or "0"
        return CheckResult(
            name="ChromaDB",
            status="pass",
            detail=f"Connected to {CHROMA_PERSIST_DIRECTORY}. Collections: {collections_count}.",
        )
    except BaseException as exc:
        return CheckResult(
            name="ChromaDB",
            status="fail",
            detail=f"Failed to open ChromaDB: {exc}",
        )


def check_huggingface_model_access() -> CheckResult:
    if not HUGGINGFACE_API_KEY:
        return CheckResult(
            name="Hugging Face Model Access",
            status="fail",
            detail="HUGGINGFACE_API_KEY is missing.",
        )

    try:
        client = InferenceClient(api_key=HUGGINGFACE_API_KEY)
        response = client.chat_completion(
            model=HUGGINGFACE_MODEL,
            messages=[{"role": "user", "content": "Reply with OK"}],
            max_tokens=8,
            temperature=0.0,
        )
        text = response.choices[0].message.content if response and response.choices else ""
        if not text:
            raise RuntimeError("Empty response from model.")
        return CheckResult(
            name="Hugging Face Model Access",
            status="pass",
            detail=f"Model reachable: {HUGGINGFACE_MODEL}",
        )
    except BaseException as exc:
        return CheckResult(
            name="Hugging Face Model Access",
            status="fail",
            detail=f"Failed to invoke model {HUGGINGFACE_MODEL}: {exc}",
        )


def run_checks(skip_llm: bool, repair_chroma: bool) -> list[CheckResult]:
    chroma_result = check_chroma()
    results = [check_env(require_key=not skip_llm)]
    if repair_chroma and chroma_result.status == "fail":
        backup_dir = repair_chroma_directory()
        chroma_result = CheckResult(
            name="ChromaDB",
            status="fail",
            detail=(
                f"{chroma_result.detail} Auto-repair moved the old DB to {backup_dir}. "
                "Re-run the health check."
            ),
        )
    results.append(chroma_result)
    if skip_llm:
        results.append(
            CheckResult(
                name="Hugging Face Model Access",
                status="skip",
                detail="Skipped by --skip-llm. This does not prove the model is callable.",
            )
        )
    else:
        results.append(check_huggingface_model_access())
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pre-flight checks for the RAG app.")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip the remote model call. A missing API key is reported as skip, not pass.",
    )
    parser.add_argument(
        "--repair-chroma",
        action="store_true",
        help="If the Chroma check fails, move the current DB aside and create an empty one.",
    )
    args = parser.parse_args()

    results = run_checks(skip_llm=args.skip_llm, repair_chroma=args.repair_chroma)
    failed = [result for result in results if result.status == "fail"]

    print("RAG Health Check")
    print("=" * 40)
    for result in results:
        print(f"[{result.status.upper()}] {result.name}: {result.detail}")

    print("=" * 40)
    if failed:
        print(f"Overall: FAIL ({len(failed)} check(s) failed)")
        return 1

    print("Overall: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
