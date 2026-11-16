"""MerOps assistant agent.

Architecture (see README): model + tools + loop + state.

- ``agent.llm``     : model adapters (OpenAI-compatible + offline mock)
- ``agent.tools``   : tool schemas, registry, argument validation
- ``agent.loop``    : the think -> act -> observe loop
- ``agent.memory``  : session/transcript persistence
"""

__version__ = "0.1.0"
