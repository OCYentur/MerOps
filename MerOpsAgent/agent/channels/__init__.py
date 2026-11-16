"""Channels: how a human reaches the agent.

Every channel does the same three things:

1. map the incoming message to a stable session id,
2. hand the stored transcript to the agent,
3. store the agent's reply.

That is why a Slack user and a web user can share one process, and why the
process can be moved to a remote host without changing a line of the agent.
"""
