#!/usr/bin/env bash
#
# tools/rename_project.sh -- rename a Phorm subproject across the tree.
#
# Renames every string occurrence of FROM → TO in git-tracked files,
# then `git mv`s the directory and the matching .vcxproj / .filters
# files. Prints `git diff --stat` for review. Does NOT commit.
#
# Usage :  tools/rename_project.sh FROM TO
#
# One rename per run: review git diff, build, commit, then the next.
#
# What it touches : every file `git ls-files` returns that contains the
# string FROM. This automatically excludes build outputs (x64/), Visual
# Studio caches (.vs/), the trace/ scratch dir, scripts/*.pmod, and
# anything else gitignored.
#
# What it does NOT touch :
#   * Untracked files (scratch python migrations in tools/, etc.).
#   * Binary tracked files like .lib / .dll (grep finds no matches, so
#     sed never opens them).
#
# Safety properties :
#   * FROM must NOT be a substring of any other identifier in the tree,
#     or a naive sed s/// is unsafe. Check before running.
#   * The .sln file's GUIDs don't contain the project names, so the
#     identity of each project survives the rename ; only the
#     human-readable name and the relative path change.

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 FROM TO" >&2
    exit 64
fi

FROM="$1"
TO="$2"

if [ "$FROM" = "$TO" ]; then
    echo "error: FROM and TO are identical ($FROM)" >&2
    exit 65
fi

if [ ! -d "$FROM" ]; then
    echo "error: directory $FROM/ does not exist (cwd: $(pwd))" >&2
    exit 66
fi

if [ -d "$TO" ]; then
    echo "error: directory $TO/ already exists -- refusing to overwrite" >&2
    exit 67
fi

echo "==> rename: $FROM -> $TO"

# 1. Identify the universe of files containing FROM.
#    git ls-files restricts to tracked files only ; xargs grep finds the
#    subset that actually mentions FROM.
TARGETS="$(git ls-files | xargs grep -l "$FROM" 2>/dev/null || true)"

if [ -z "$TARGETS" ]; then
    echo "==> no tracked files reference '$FROM' ; only the directory rename will happen."
fi

NUM_TARGETS=$(echo "$TARGETS" | grep -c . || true)
echo "==> string replace in $NUM_TARGETS file(s)"

# 2. Replace FROM -> TO in each target file. Plain s/// (see the
#    substring rule above).
#    Use a temp delimiter that can't appear in project names.
#
#    NOTE: after `sed -i` we MUST `git add` the touched files. The
#    `git mv` below only stages the directory rename ; without an
#    explicit `git add` here, a follow-on `git commit` would capture
#    the moves but leave the cross-reference edits as unstaged working-
#    tree changes.
if [ -n "$TARGETS" ]; then
    echo "$TARGETS" | xargs sed -i "s|$FROM|$TO|g"
    echo "$TARGETS" | xargs git add --
fi

# 3. Move the directory and the project files inside it.
#    `git mv` preserves history. The .vcxproj and .vcxproj.filters
#    sitting at $FROM/$FROM.vcxproj need a two-step rename : first the
#    dir, then the files inside (whose names still contain FROM at this
#    point even though their CONTENT was already rewritten by sed).

echo "==> git mv $FROM -> $TO"
git mv "$FROM" "$TO"

if [ -f "$TO/$FROM.vcxproj" ]; then
    echo "==> git mv $TO/$FROM.vcxproj -> $TO/$TO.vcxproj"
    git mv "$TO/$FROM.vcxproj" "$TO/$TO.vcxproj"
fi

if [ -f "$TO/$FROM.vcxproj.filters" ]; then
    echo "==> git mv $TO/$FROM.vcxproj.filters -> $TO/$TO.vcxproj.filters"
    git mv "$TO/$FROM.vcxproj.filters" "$TO/$TO.vcxproj.filters"
fi

# 4. Show what changed.
echo "==> done. review:"
git diff --cached --stat
echo
echo "next: build + verify (README, \"Building\"), then \`git commit\`."
