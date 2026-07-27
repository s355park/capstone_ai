"""Conventional RunPod Serverless entry point.

Keeping the start call in this root-level file lets RunPod's GitHub scanner
recognize the repository as a queue-based Serverless worker.
"""

import runpod

from serverless_worker import get_model, handler


if __name__ == "__main__":
    # Warm the model before the worker accepts its first job.
    get_model()
    runpod.serverless.start({"handler": handler})
