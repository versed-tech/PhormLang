# phorm_exe.sh -- sourced by the shell tools: `phorm_exe_of ROOT` prints the phorm compiler of
# PhormLang worktree ROOT, as scripts/modules/phorm_build.phorm's phorm_exe_of does for the Phorm
# programs.
#
#     . "$(dirname "${BASH_SOURCE[0]}")/phorm_exe.sh"
#     PHORM=$(phorm_exe_of "$ROOT")
#
# Windows (Git Bash): the tree's x64/Release/phorm.exe (MSBuild), else its build/phorm.exe (CMake,
# gcc or clang). Elsewhere its Linux build, kept outside
# the tree: PHORM_BUILD_DIR when set, else ~/phorm-build-<the worktree's directory name> when it
# holds phorm, else the tree's own build/ (the README's `cmake -B build`).
#
# PHORM_BUILD_DIR is read here once and taken out of the environment: phorm refuses to run with a
# PHORM_ variable it does not know, and the tool sourcing this runs phorm next.
_phorm_build_dir=${PHORM_BUILD_DIR:-}
unset PHORM_BUILD_DIR
phorm_exe_of() {
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) if [ -f "$1/x64/Release/phorm.exe" ]; then echo "$1/x64/Release/phorm.exe"
                              else echo "$1/build/phorm.exe"; fi ;;
        *) local tree out
           tree=$(cd "$1" && pwd -P)
           out="${_phorm_build_dir:-$HOME/phorm-build-$(basename "$tree")}/phorm"
           [ -n "$_phorm_build_dir" ] || [ -f "$out" ] || out="$1/build/phorm"
           echo "$out" ;;
    esac
}
