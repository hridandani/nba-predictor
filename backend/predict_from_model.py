from __future__ import annotations

import json
import sys

from .ml_training import predict_from_features


def main() -> None:
    payload = json.loads(sys.stdin.read())
    prediction = predict_from_features(payload)
    sys.stdout.write(json.dumps(prediction))


if __name__ == "__main__":
    main()
