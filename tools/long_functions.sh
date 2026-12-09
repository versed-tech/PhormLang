#!/usr/bin/env bash
# tools/long_functions.sh [min-lines] -- the long-function census.
#
# Every C++ function in the compiler's source trees longer than min-lines (default 250), longest
# first, as `lines<TAB>name<TAB>file:line`. Taken mechanically: a definition at column 0 (a name
# then "(", no ";" before its "{") to the closing brace at column 0, so a count can be off by a
# nested definition; the order is what matters. Tests (conphorm), bench and generated sources
# (*.gen.cpp) are left out.
MIN=${1:-250}
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
for f in $(git ls-files '*.cpp' | grep -vE '^(conphorm|bench|scripts)/|\.gen\.cpp$'); do
  awk -v F="$f" -v MIN="$MIN" '
    !inBody && !pending && /^[A-Za-z_~][^;]*\(/ &&
        $0 !~ /^(struct|class|enum|union|namespace|typedef|using|template|#|static_assert|extern "C")/ {
      pending = 1; start = NR; sig = $0
      if ($0 ~ /\{[ \t]*(\/\/.*)?$/) { inBody = 1; pending = 0 }
      else if ($0 ~ /;[ \t]*(\/\/.*)?$/) { pending = 0 }
      next
    }
    pending {
      sig = sig " " $0
      if ($0 ~ /;[ \t]*(\/\/.*)?$/ && $0 !~ /\{/) { pending = 0; next }
      if ($0 ~ /\{[ \t]*(\/\/.*)?$/) { inBody = 1; pending = 0 }
      next
    }
    inBody && /^\}/ {
      inBody = 0
      s = sig; sub(/\(.*/, "", s); n = split(s, w, /[ \t*&]+/)
      if (NR - start + 1 > MIN) printf "%d\t%s\t%s:%d\n", NR - start + 1, w[n], F, start
    }
  ' "$f"
done | sort -t$'\t' -k1,1nr
