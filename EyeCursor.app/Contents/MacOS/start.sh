#!/bin/bash
# Launcher inside the app bundle so macOS attributes camera + motion permissions to this app.
DIR="$(cd "$(dirname "$0")/../../.." && pwd)"   # the folder that contains EyeCursor.app
exec /usr/bin/arch -arm64 "$DIR/.venv/bin/python" -u "$DIR/eye_cursor.py" "$@" > /tmp/eye_cursor.log 2>&1
