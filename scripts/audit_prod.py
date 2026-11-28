"""Rule #20: Standalone production configuration audit CLI for Verity ML Service."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings, validate_prod_env  # noqa: E402


def main() -> int:
    try:
        cfg = load_settings()
        validate_prod_env(cfg)
        print("PASS: ML Service production configuration audit passed.")
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
