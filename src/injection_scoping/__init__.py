"""Does least-privilege tool scoping add to a prompt-level defence against prompt injection?

See PREREGISTRATION.md for the design. This package wires four agent configurations
onto AgentDojo v1.2.2 and records one row per case.
"""

BENCHMARK_VERSION = "v1.2.2"
CONDITIONS = ("baseline", "spotlight", "scoped", "spotlight+scoped")
