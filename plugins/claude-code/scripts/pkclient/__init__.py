"""The promptkeep client inside the Claude Code plugin. Standard library only, Python 3.9+.

Bottom up: ``state`` (the private directory: config, locks, log) -> ``sessions``
(which bytes of which file belong to whom) -> ``hook`` and ``upload`` -> ``cli``.
"""

# Must equal "version" in .claude-plugin/plugin.json; a test holds the two together.
VERSION = "0.1.0"
