"""Conventional RunPod Serverless entry point.

Keeping the start call in this root-level file lets RunPod's GitHub scanner
recognize the repository as a queue-based Serverless worker.
"""

import runpod

from serverless_worker import handler


if __name__ == "__main__":
    # Register immediately. The handler lazy-loads the model on the first job,
    # allowing RunPod to finish worker initialization and track model startup.
    runpod.serverless.start({"handler": handler})
