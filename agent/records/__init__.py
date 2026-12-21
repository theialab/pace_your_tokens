"""Persist and replay episode records.

- `agent.records.store` -- the episode store and the dashboard record read from it.
- `agent.records.repository` -- serialised access to durable episode records.
- `agent.records.replay` -- the steps of a recorded episode, rebuilt without a simulator.
"""
