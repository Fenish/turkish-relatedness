#!/usr/bin/env bash
# Zemberek surface-form table: data/work/morph/forms.tsv (surface -> lemma) and ascii.tsv (ascii typing -> word).
# CPU only, about a minute. Needs a JDK >= 17 and the Zemberek 0.20 jars in $ZEMBEREK/lib.
set -euo pipefail
cd "$(dirname "$0")"
ZEMBEREK=${ZEMBEREK:-$HOME/.local/zemberek}
THREADS=${THREADS:-6}
OUT=$(python3 -c 'import sys; sys.path.insert(0, ".."); from common import WORK; print(WORK)')/morph
CP="build:$ZEMBEREK/lib/*"
JAVA=(java -Xmx6g -cp "$CP")
PY=(python3 build.py)
mkdir -p build "$OUT/tmp"
javac -cp "$ZEMBEREK/lib/*" -d build Morph.java
T=$OUT/tmp
"${PY[@]}" surfaces
"${JAVA[@]}" Morph generate "$T/lemmas.txt" "$T/gen.tsv" "$THREADS"
"${PY[@]}" all-surfaces
"${JAVA[@]}" Morph analyze "$T/surfaces.txt" "$T/ana.tsv" "$THREADS"
"${JAVA[@]}" Morph analyze "$T/surfaces-gen.txt" "$T/ana-gen.tsv" "$THREADS"
"${PY[@]}" forms
"${PY[@]}" akeys
"${JAVA[@]}" Morph ascii "$T/akeys.txt" "$T/ascii.raw" "$THREADS"
"${PY[@]}" ascii
