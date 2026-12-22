"""The promptkeep hub: a server that stores whole Claude Code sessions.

Separate from the rest of the package on purpose. The library records the LLM
calls *your code* makes, in a local file, and sheds telemetry rather than slow
a request down; the hub receives other machines' sessions over HTTP and may
not lose a line it has acknowledged. So it has its own tables, its own
database file and its own write path, and shares nothing with ``storage``.

Imported lazily by ``promptkeep.cli``: it needs the ``hub`` extra. The wire
contract is docs/hub/PROTOCOL.md.
"""
