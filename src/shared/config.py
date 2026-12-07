"""Proposed simulation parameters; all times are virtual seconds."""
TOOL_CONFIG = {
    'calculator': dict(cost=.1, delay=.2, success_probability=.98, failure_probability=.02, quality=.98, incomplete_probability=.01),
    'retriever': dict(cost=.3, delay=.5, success_probability=.90, failure_probability=.10, quality=.90, incomplete_probability=.10),
    'web_search': dict(cost=.8, delay=1.5, success_probability=.85, failure_probability=.15, quality=.88, incomplete_probability=.20),
    'database': dict(cost=.4, delay=.7, success_probability=.95, failure_probability=.05, quality=.96, incomplete_probability=.05),
}
