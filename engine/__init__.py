"""Engine layer: data source wrapper, deterministic trending + clustering.

Everything countable lives here (fetching, filtering, velocity math, embeddings,
agglomerative grouping). No LLM calls — that is the ``agent/`` layer's job.
"""
