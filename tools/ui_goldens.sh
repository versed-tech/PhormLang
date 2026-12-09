#!/usr/bin/env bash
# Regenerate the golden shot set for one theme pack.
#
#   tools/ui_goldens.sh [pack] [profile] [--bless]   defaults: quiet-dark off
#
# --bless accepts the set just produced as the new baseline in trace/gold_baseline,
# images and transcripts together. Compare a scene against the baseline with:
#
#   PHORM_JIT=1 phorm tools/png_diff.phorm trace/gold_baseline/G0.png <new>/G0.png
#   PHORM_JIT=1 phorm tools/frame_trace.phorm --diff \
#       trace/gold_baseline/G0.png.trace.txt <new>/G0.png.trace.txt
#
# PHORM_JIT=1 IS NOT DECORATION HERE. The JIT is the default, but a stray PHORM_JIT=0 in the
# shell would undo it, and png_diff walks a
# million pixels: measured, one comparison is 9.2s interpreted against
# 0.42s under the JIT, and the transcript diff 2.3s against 0.29s. Over a full
# set that is the difference between about five minutes of waiting and about
# fifteen seconds. The regen loop below exports it once for the same reason -- a
# scene shoots in 3.2s rather than 11.6s -- so only these hand-run comparisons
# ever needed it spelled out.
#
# Reach for the transcript first: it names the paint call that changed, where the
# image can only say how many pixels moved.
#
# Writes trace/ui_goldens/<pack>/<scene>.png, one per scene, and prints what it
# produced.
#
# WHY A SCRIPT AND NOT COMMITTED BINARIES: a committed PNG set is a diff nobody
# can read that grows every time a colour moves. The reproducible thing is the
# RECIPE, so the recipe is what lives in the repo; trace/ is gitignored, so the
# shots stay local by construction.
#
# The process it serves: change a pack, regen, put the new set beside the
# old one, and have a HUMAN accept it. Nothing here decides whether a look is
# better -- it only makes the two comparable.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# --bless is stripped from the positional arguments before the pack and profile
# are read, so it can be written anywhere on the line rather than only last.
BLESS=0
ARGS=""
for a in "$@"; do
    if [ "$a" = "--bless" ]; then BLESS=1; else ARGS="$ARGS $a"; fi
done
# Deliberately unquoted: re-splitting the kept arguments back into $1/$2 is the
# whole point, and these are two short identifiers with no spaces.
set -- $ARGS

PACK="${1:-quiet-dark}"
# `off`, matching the product default.
# Goldens shoot what a user actually sees, and they are judged with no
# post-process running: a vignette hides exactly the flat, muddy middle that a
# token pass exists to find. G6 still overrides to `crt` below, which is what
# keeps the shader path exercised.
PROFILE="${2:-off}"

# LINUX RENDERS HEADLESS (GL_KIT_HEADLESS=1, set below), not into an X11 window,
# so the demo draws into an EGL surfaceless FBO on llvmpipe -- software,
# and byte-identical run to run and across machines -- with the REPO's fonts, because
# the default search list finds different faces on different hosts. Its shots are a
# SEPARATE set with a separate baseline: another driver differs in the low bits.
SUFFIX=""
. "$ROOT/tools/phorm_exe.sh"
PHORM="${PHORM_BIN:-$(phorm_exe_of "$ROOT")}"
case "$(uname -s)" in
    Linux)
        SUFFIX="-linux"
        export GL_KIT_HEADLESS=1 LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
        export UI_FONT_DIR="$ROOT/scripts/fonts"
        ;;
esac
DEMO="$ROOT/scripts/ui_gl_demo.phorm"
OUT="$ROOT/trace/ui_goldens/$PACK$SUFFIX"
TMP="$ROOT/trace/ui_goldens/.cfg$SUFFIX"
# The accepted set, which every regen is compared against. One directory, not one
# per pack: the baseline is "the look as it stands", and a pack swap is a change
# TO it rather than a second thing to keep beside it. One per PLATFORM, though.
BASE="$ROOT/trace/gold_baseline$SUFFIX"

if [ ! -x "$PHORM" ]; then
    echo "no phorm binary at $PHORM -- build first (README, \"Building\";" \
         "PHORM_BIN overrides the Linux path)" >&2
    exit 1
fi

mkdir -p "$OUT" "$TMP"

export PHORM_MODULES_PATH="$ROOT/scripts/modules"
export PHORM_JIT=1

# G6 is G0 under the retro chain, so it differs by CONFIG rather than by
# composition -- which is why the profile is per scene here and not global.
#
# G7 (a tab moved to its own window and folded back), G8 (the file tree) and G9
# (the diff). G7 OPENS A SECOND WINDOW while it composes and closes it again; what
# it shoots is the main window afterwards, which is the frame that fails if either
# direction of the round trip lost something. G8 and G9 judge that VCS colour reads
# as state without turning a listing into a christmas tree, and that diff bands read
# as shapes without turning a file into stripes.
#
# G10 is shot MID-SCROLL on purpose. A code block at rest is indistinguishable from
# one that simply fits, and what needs looking at is that the code moved sideways
# while the paragraphs around it did not.
#
# READING A CRASH HERE: the stack's TOP frames are the crash, its BOTTOM frames the
# cause -- read the deepest frame first. Every scene fails IDENTICALLY on a bug in one
# page, because the demo builds every page at startup regardless of which scene is
# being shot, so "even G10 fails" is not evidence that G10 is involved. A run that
# cannot take the window's focus produces the transcript alone; that is the UNFOCUSED
# outcome documented below, a usable result and not a symptom.
scene_profile() {
    case "$1" in
        G6) echo "crt" ;;
        *)  echo "$PROFILE" ;;
    esac
}

made=0
traced=0
skipped=""
# WHAT DREW THE SET, from each shot's `[shot] ... renderer=` line. Recorded beside
# the images and blessed with them: a comparison across a renderer change is not a
# regression test, and saying so beats a wall of +-1 pixels.
RENDERERS="$OUT/renderer.txt"
: > "$RENDERERS"
for scene in G0 G1 G2 G3 G4 G5 G6 G7 G8 G9 G10 G13; do
    prof="$(scene_profile "$scene")"
    cfg="$TMP/$scene.json"
    printf '{ "themePack": "%s", "effects": { "profile": "%s" } }\n' "$PACK" "$prof" > "$cfg"

    png="$OUT/$scene.png"
    rm -f "$png"
    log="$TMP/$scene.log"

    # UI_FRAME_TRACE ALWAYS ON, so every shot carries a <shot>.trace.txt: one line
    # per backend paint call for exactly the frame that was captured (see the
    # FRAME TRACE block in scripts/modules/ui_gl.phorm).
    #
    # It is part of the golden set, not a debugging extra. Comparing two PNGs can
    # only ever say how many pixels moved and where; comparing two transcripts says
    # WHAT CHANGED -- a colour, a rect, or a string that got one character longer --
    # which is the sentence a person needs and the pixel count was standing in for.
    # `tools/frame_trace.phorm --diff OLD NEW` reads the pair.
    UI_CONFIG="$cfg" UI_SCENE="$scene" UI_SHOT="$png" \
        "$PHORM" -O2 --define=UI_FRAME_TRACE=1 "$DEMO" > "$log" 2>&1

    if [ -f "$png" ]; then
        printf '  %-3s %-8s %s\n' "$scene" "$prof" "$png"
        made=$((made + 1))
        printf '%s %s\n' "$scene" "$(grep -m1 -o 'renderer=.*' "$log" || echo 'renderer=?')" \
            >> "$RENDERERS"
    elif [ -f "$png.trace.txt" ]; then
        # NO PICTURE, BUT AN ANSWER. An unfocused run cannot read pixels back, so
        # the demo takes the transcript alone. That is enough to compare against a
        # baseline -- `frame_trace.phorm --diff` names the paint call that changed,
        # which is the sentence a pixel count was only ever standing in for -- so
        # this is a usable result and not a skip.
        printf '  %-3s %-8s TRACE-ONLY: %s\n' "$scene" "$prof" "$png.trace.txt"
        traced=$((traced + 1))
    else
        # A scene the demo declined to compose says so on stdout; surface that
        # reason rather than just reporting a missing file.
        why="$(grep -m1 '^\[scene\]' "$log" || true)"
        [ -z "$why" ] && why="no shot written (see $log)"
        printf '  %-3s %-8s SKIPPED: %s\n' "$scene" "$prof" "$why"
        skipped="$skipped $scene"
    fi
done

echo
echo "pack '$PACK': $made shots in $OUT  ($(cut -d' ' -f2- "$RENDERERS" | sort -u | tr '\n' ' '))"
[ "$traced" -gt 0 ] && echo "  plus $traced transcript-only (unfocused run; compare with PHORM_JIT=1 phorm tools/frame_trace.phorm --diff)"
[ -n "$skipped" ] && echo "not produced:$skipped"

# --bless: ACCEPT this set as the baseline everything is compared against.
#
# A separate, explicit act rather than something regeneration does on its own.
# The process ends with a human accepting a look, and a regen that silently
# moved the baseline would destroy the only copy of what was being compared
# against -- the failure mode where a regression is accepted by the same command
# that revealed it.
#
# REFUSES A PARTIAL SET. Blessing when a scene was skipped would leave that
# scene's old baseline in place beside ten new ones, so the set would no longer
# be one frame of anything -- and the stale one would keep passing.
if [ "$BLESS" = "1" ]; then
    echo
    if [ -n "$skipped" ]; then
        echo "NOT BLESSED:$skipped did not produce a shot." >&2
        echo "A baseline is a SET; blessing part of one leaves stale scenes that" >&2
        echo "still compare clean. Fix the skip, regen, then bless." >&2
        exit 1
    fi
    mkdir -p "$BASE"
    # The transcripts travel WITH the images. A baseline of pictures alone can
    # only ever be diffed as pictures.
    cp "$OUT"/*.png "$BASE"/
    cp "$OUT"/*.trace.txt "$BASE"/
    cp "$RENDERERS" "$BASE"/
    echo "blessed $made scenes (+ transcripts) into $BASE"
fi
exit 0
