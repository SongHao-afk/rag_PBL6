"""Retrieval-augmented generation layer: chunking, embedding, vector storage and retrieval.

Independent of the U-PIG classifier: it consumes KB documents (``upig.kb``) offline and
evidence-derived queries online.
"""
import os as _os

# A system-wide TensorFlow/Keras 3 install makes ``transformers`` import TF on first use, which
# is slow and can fail. The RAG layer is PyTorch-only; opt out unless the user set these.
_os.environ.setdefault("USE_TF", "0")
_os.environ.setdefault("USE_FLAX", "0")
