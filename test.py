from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

from CloakingEngine import run_task


def _load_dataset(path: Path):
    """Yield each JSON object from a JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def main():
    DATASET = "Your Dataset"
    API_KEY="Your API KEY"
    MODEL_PATH="Your MODEL PATH" 

    pa = argparse.ArgumentParser(description="EdgeCodeCloak batch runner")
    pa.add_argument("--dataset", default=DATASET)
    pa.add_argument("--output", default="results.json", help="Where to store results JSON")
    pa.add_argument("--api_key", default=API_KEY, help="API key")
    pa.add_argument(
        "--model_path",
        default=MODEL_PATH,
        help="Local gguf model path for privacy check",
    )
    args = pa.parse_args()

    dataset_path = Path(args.dataset).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for task in _load_dataset(dataset_path):
        task_id: str = task.get("task_id", "unknown")
        prompt: str = task.get("prompt", "")

        try:
            generated, anon_code = run_task(prompt, api_key=args.api_key, local_model_path=args.model_path)

            results.append({"task_id": task_id, "prompt": prompt,
                            "anon_prompt":anon_code, "generated_code": generated})
            
            print(f"[✓] {task_id}")
        except Exception as exc:
            results.append({"task_id": task_id, "error": str(exc)})
            print(f"[✗] {task_id}: {exc}")

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"Saved {len(results)} results → {output_path}")


if __name__ == "__main__":
    main()
