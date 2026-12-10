#!/usr/bin/env bash
# make_anonymous_mirror.sh — copy this repo into an anonymized directory for
# double-blind review (e.g. ACL Rolling Review supplementary material).
#
# Usage:
#   scripts/make_anonymous_mirror.sh OUTPUT_DIR
#
# What it does:
#   - copies only the files git tracks (working-tree versions), so no .git
#     directory, no commit history or author metadata, no .env or local DBs;
#   - drops files that cannot be anonymized by substitution: the named
#     preprint and course report (paper/), the course presentation, and
#     this script (it lists the names it removes);
#   - in every remaining text file, replaces the authors' and co-authors'
#     names, their institution, e-mail addresses and the repository's GitHub
#     URLs, and deletes README lines that only exist to credit people;
#   - fails if any identifying pattern is still present afterwards.
#
# The script and its test are left out of the mirror (they name the patterns).
#
# It never touches the repository itself. The list of what was removed is
# printed and saved next to the mirror as OUTPUT_DIR.report.txt (outside the
# mirror, because the report itself names what it removed).
#
# Third-party URLs (dependency sponsor links, docs pages) are left alone.
# Review the output before uploading: this is pattern-based, not a guarantee.

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1%/}"
REPORT="${OUT}.report.txt"

if [[ -e "$OUT" && -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
  echo "error: $OUT exists and is not empty" >&2
  exit 1
fi
case "$(cd "$(dirname "$OUT")" 2>/dev/null && pwd)/" in
  "$REPO"/*) echo "error: output must be outside the repository" >&2; exit 1 ;;
esac

# Files and directories left out of the mirror entirely (paths relative to the repo).
DROP_PREFIXES=(
  "paper/"                          # named preprint, its PDF, checklist, co-authored course report
  "presentation.html"               # course presentation with names on the title slide
  "scripts/make_anonymous_mirror.sh"  # this script names everything it removes
  "tests/test_anonymous_mirror.py"    # its test, which names the same patterns
)

# Identifying patterns (Perl regexes, case-insensitive) and their replacements,
# applied in this order. GitHub URLs of the owner's account come first so the
# account name inside them is not replaced piecemeal.
SUBST=(
  'git@github\.com:sandeepvijayarao09/[\w.-]+'      '[repository URL anonymized]'
  'https?://github\.com/sandeepvijayarao09/[\w./#?=&%-]*' '[repository URL anonymized]'
  'github\.com/sandeepvijayarao09/[\w./#?=&%-]*'    '[repository URL anonymized]'
  'sandeepvijayarao09'                              'anonymous'
  '[\w.+-]+@(?:[\w-]+\.)+(?:edu|com|org|net|io|ai)\b' '[email anonymized]'
  'Sai\s+Sandeep\s+Kumar'                            'Anonymous'
  'Sandeep\s+Vijayarao'                              'Anonymous'
  'Zichen\s+Qi'                                      'Anonymous'
  'Yalin\s+Sun'                                      'Anonymous'
  'Vijayarao'                                        'Anonymous'
  'Zichen|Yalin'                                     'Anonymous'
  'Khoury\s+College(?:\s+of\s+Computer\s+Sciences)?' '[institution anonymized]'
  'Northeastern(?:\s+University)?'                   '[institution anonymized]'
  'Khoury'                                           '[institution anonymized]'
  '\bsandeep\b'                                      'alice'
)

# README lines removed outright (they exist only to credit or link people).
# (the project-tree lines name files the mirror drops)
README_DROP_LINES='^- \*\*What I did:\*\*|actions/workflows/ci\.yml/badge\.svg|^[^ ]+ paper/ |^[^ ]+ presentation\.html '
# README paragraph removed outright: from its first line to its last line.
README_DROP_FROM='^Built at Northeastern University'
README_DROP_TO='are by Sandeep Vijayarao\.$'

# Pattern that must not survive anywhere in the mirror.
CHECK='sandeep|vijayarao|zichen|yalin|northeastern|khoury|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.(edu|com|org|net|io|ai)\b'

mkdir -p "$OUT"
: > "$REPORT"
log() { printf '%s\n' "$*" | tee -a "$REPORT"; }

log "Anonymous mirror of $(basename "$REPO") -> $OUT"
log "Source: git-tracked files of the working tree (no .git, no history, no untracked files)"
log ""
log "== Files dropped =="

copied=0
while IFS= read -r -d '' f; do
  drop=""
  for p in "${DROP_PREFIXES[@]}"; do
    [[ "$f" == "$p" || "$f" == "$p"* ]] && drop=1
  done
  if [[ -n "$drop" ]]; then
    log "  $f"
    continue
  fi
  [[ -e "$REPO/$f" ]] || continue            # deleted in the working tree
  mkdir -p "$OUT/$(dirname "$f")"
  cp -p "$REPO/$f" "$OUT/$f"
  copied=$((copied + 1))
done < <(git -C "$REPO" ls-files -z)

log ""
log "== README lines removed =="
if [[ -f "$OUT/README.md" ]]; then
  export L="$README_DROP_LINES" A="$README_DROP_FROM" B="$README_DROP_TO"
  perl -ne 'print "  README.md:$.: $_" if /$ENV{L}/ || (/$ENV{A}/ .. /$ENV{B}/)' \
    "$OUT/README.md" | tee -a "$REPORT"
  perl -i -ne 'print unless /$ENV{L}/ || (/$ENV{A}/ .. /$ENV{B}/)' "$OUT/README.md"
fi

log ""
log "== Substitutions (file:line: original text) =="
while IFS= read -r -d '' f; do
  # text files only
  if ! LC_ALL=C grep -Iq . "$f" 2>/dev/null; then continue; fi
  # quick pre-filter: skip files no pattern can match
  LC_ALL=C grep -Eiq 'sandeep|vijayarao|zichen|yalin|northeastern|khoury|@' "$f" || continue
  for ((i = 0; i < ${#SUBST[@]}; i += 2)); do
    pat="${SUBST[i]}"; rep="${SUBST[i+1]}"
    if PAT="$pat" perl -ne 'BEGIN{$p=$ENV{PAT}} $hit=1 if /$p/i; END{$?=$hit?0:1}' "$f"; then
      PAT="$pat" perl -ne 'BEGIN{$p=$ENV{PAT}} if (/$p/i) { chomp; print "  '"${f#"$OUT"/}"':$.: $_\n" }' "$f" \
        | cut -c1-220 | tee -a "$REPORT"
      PAT="$pat" REP="$rep" perl -i -pe 'BEGIN{$p=$ENV{PAT}; $r=$ENV{REP}} s/$p/$r/gi' "$f"
    fi
  done
done < <(find "$OUT" -type f -print0)

log ""
log "== Check =="
leftover="$(cd "$OUT" && LC_ALL=C grep -rEain "$CHECK" . | grep -v -E 'github\.com/sponsors/' || true)"
if [[ -n "$leftover" ]]; then
  log "FAILED: identifying text remains:"
  printf '%s\n' "$leftover" | cut -c1-220 | tee -a "$REPORT"
  exit 1
fi
log "OK: $copied files copied; no names, e-mails, institution or repository URLs remain."
log "Not covered: content of binary files other than a text scan (router/models/*.joblib"
log "were scanned above), and writing style. Inspect the mirror before uploading."
