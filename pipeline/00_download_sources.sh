#!/usr/bin/env bash
# Downloads the open data sources into data/raw/ (about 1.5 GB; resumable with curl -C -).
# TDK Güncel Türkçe Sözlük is NOT downloaded: it has no open licence. See README ("Data sources").
set -euo pipefail
cd "$(dirname "$0")/.."
RAW="${TRREL_PATHS_DATA:-data}/raw"
mkdir -p "$RAW"

get() {  # url out
  if [ -s "$RAW/$2" ]; then echo "ok   $2"; return; fi
  echo "get  $2  <- $1"
  curl -fL --retry 3 -C - -o "$RAW/$2.part" "$1" && mv "$RAW/$2.part" "$RAW/$2"
}

cfg() { python3 -c "import tomllib,sys; print(tomllib.load(open('pipeline/config.toml','rb'))['sources'][sys.argv[1]])" "$1"; }

get "$(cfg wikipedia_dump)"   trwiki-latest-pages-articles.xml.bz2   # Turkish Wikipedia, CC BY-SA
get "$(cfg wiktionary_dump)"  trwiktionary.xml.bz2                   # Turkish Wiktionary, CC BY-SA
get "$(cfg kenet)"            kenet.xml                              # KeNet / TurkishWordNet (see README for licence)
get "$(cfg word_list)"        words.txt                              # Turkish headword list
get "$(cfg subtitle_freq)"    tr_full.txt                            # OpenSubtitles frequency list, CC BY-SA 4.0
get "$(cfg fasttext_vectors)" cc.tr.300.vec.gz                       # fastText Common Crawl vectors, CC BY-SA 3.0

if [ -s "$RAW/gts.json" ]; then
  echo "ok   gts.json (TDK, user-supplied; stays local)"
else
  echo "note gts.json not found: run 05_build_dict.py with --no-tdk (or supply it yourself, see README)"
fi
