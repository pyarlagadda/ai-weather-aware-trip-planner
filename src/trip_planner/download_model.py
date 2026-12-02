"""Explicit, one-time download. Inference never downloads model files."""
from pathlib import Path

REPO = "Qwen/Qwen3-4B-GGUF"
REVISION = "bc640142c66e1fdd12af0bd68f40445458f3869b"
FILENAME = "Qwen3-4B-Q4_K_M.gguf"


def main() -> None:
    from huggingface_hub import hf_hub_download

    destination = Path("models").resolve()
    print(f"Downloading {REPO}/{FILENAME} (~2.5 GB) to {destination}", flush=True)
    path = hf_hub_download(repo_id=REPO, filename=FILENAME, revision=REVISION,
                           local_dir=destination, token=False)
    print(f"Model ready: {path}")


if __name__ == "__main__":
    main()
