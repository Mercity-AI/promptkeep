"""Entry point behind launch.sh: ``main.py hook``, ``main.py upload`` or a CLI command.

Only the hook's own modules are imported for a hook, which runs on every prompt
and has to be quick; HTTP and argparse are loaded for the other two alone.
"""

import os
import sys


def main():
    """Dispatch on the first argument and return the process's exit code."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""

    # Everything past this point is written for 3.9 syntax and library.
    if sys.version_info < (3, 9):  # noqa: UP036 - this check is what keeps it true
        if command != "hook":
            print("promptkeep: needs Python 3.9 or newer, found " + sys.version.split()[0])
        return 0

    # -I leaves this directory off the path. The umask makes every file private.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.umask(0o077)

    # Whatever is wrong with this Python, it is not Claude Code's problem.
    if command == "hook":
        try:
            from pkclient import hook

            return hook.main()
        except Exception:
            return 0
    if command == "upload":
        from pkclient import upload

        return upload.main()

    from pkclient import cli

    return cli.main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
