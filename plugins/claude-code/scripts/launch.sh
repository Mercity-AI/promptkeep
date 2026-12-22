#!/bin/sh
# Finds a python3 and hands over to main.py with the same arguments and stdin.
#
#   launch.sh hook            called by hooks.json; exits 0 and stays silent whatever happens
#   launch.sh setup ...       every other argument is a command of the CLI

# Says why nothing can run: to a person typing a command, never to a hook.
unavailable() {
    [ "$1" = hook ] || echo "promptkeep: $2"
    exit 0
}

# Native Windows has no fcntl or detached sessions; WSL reports itself as Linux.
os=$(uname -s)
case "$os" in
    MINGW* | MSYS* | CYGWIN*) unavailable "$1" "Windows is supported through WSL only." ;;
esac

# On a Mac without the developer tools /usr/bin/python3 is a stub that opens an
# install dialog, so it only counts once xcode-select says the tools are there.
python=
for candidate in "$(command -v python3)" /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    [ -x "$candidate" ] || continue
    if [ "$os" = Darwin ] && [ "$candidate" = /usr/bin/python3 ]; then
        xcode-select -p >/dev/null 2>&1 || continue
    fi
    python=$candidate
    break
done
[ -n "$python" ] || unavailable "$1" "python3 was not found on this machine."

# -I and -S keep the user's environment and site-packages out, and start faster.
exec "$python" -I -S "$(dirname "$0")/main.py" "$@"
