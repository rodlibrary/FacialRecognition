#!/usr/bin/env bash
# Mac/Linux: start the app with the same launcher window as on Windows.
# Run it with:  bash start_app.sh
cd "$(dirname "$0")"
for py in python3.11 python3.12 python3; do
    if command -v "$py" >/dev/null 2>&1; then
        exec "$py" "Start Athlete App.pyw"
    fi
done
echo "Python is not installed. Install Python 3.11 from https://www.python.org/downloads/ and try again."
