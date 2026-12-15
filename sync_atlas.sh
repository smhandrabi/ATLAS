#!/usr/bin/env bash

set -euo pipefail

SOURCE="/d/ATLAS"
DEST="/d/ATLAS_github_backup"

echo "================================================"
echo "          ATLAS SYNCHRONIZATION"
echo "================================================"

# Verify source and destination
if [[ ! -d "$SOURCE" ]]; then
    echo "ERROR: Source directory not found."
    exit 1
fi

if [[ ! -d "$DEST/.git" ]]; then
    echo "ERROR: Destination is not a Git repository."
    exit 1
fi

cd "$DEST"

# Check for uncommitted changes
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "ERROR: Git repository has uncommitted changes."
    echo "Commit or discard them before synchronizing."
    exit 1
fi

echo
echo "Comparing Python scripts..."
echo

CHANGED=0
MISSING=0

for FILE in "$SOURCE"/*.py; do

    [[ -f "$FILE" ]] || continue

    NAME=$(basename "$FILE")
    TARGET="$DEST/$NAME"

    if [[ ! -f "$TARGET" ]]; then
        echo "NEW: $NAME"
        cp "$FILE" "$TARGET"
        CHANGED=$((CHANGED + 1))

    elif ! cmp -s "$FILE" "$TARGET"; then
        echo "UPDATED: $NAME"
        cp "$FILE" "$TARGET"
        CHANGED=$((CHANGED + 1))
    fi

done

echo
echo "================================================"
echo "Synchronization comparison complete."
echo "Changed or new files: $CHANGED"
echo "================================================"

if [[ "$CHANGED" -eq 0 ]]; then
    echo "All Python scripts are already synchronized."
else
    echo
    echo "Review the changes using:"
    echo "git status"
    echo
    echo "No commit or push was performed."
fi