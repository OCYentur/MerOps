"""Domain actions: one tool per thing the agent can do for a user.

Each module registers tools on a shared ``ToolRegistry``. Tools that change
the outside world are flagged ``dangerous=True`` so the approval broker can
gate them.
"""
