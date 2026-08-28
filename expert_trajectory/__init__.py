"""Utilities for Token+LMAPF offline data preparation.

This package intentionally keeps trajectory collection and action segmentation
separate from policy learning / ConditionalAutoencoder training.  The outputs are JSONL records
that can later be converted to tensors for a ConditionalAutoencoder tokenizer:

    (local_static_map, action_segment) -> discrete token z
"""
