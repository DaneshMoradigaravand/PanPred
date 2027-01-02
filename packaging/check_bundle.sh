#!/usr/bin/env bash
# Check that a frozen PanPred application actually carries its data.
#
# A missing data file does not break the build, it breaks the first person to
# press the button that needed it: 1.0 shipped without examples/ and 1.3.0
# without the typing databases, and both times PyInstaller was perfectly happy.
# The spec being right and the bundle being right are different claims, and
# only the second one is what people download.
#
# Usage: packaging/check_bundle.sh path/to/PanPred.app
set -euo pipefail

APP="${1:?usage: check_bundle.sh path/to/PanPred.app}"
RESOURCES="$APP/Contents/Resources"

if [[ ! -d "$RESOURCES" ]]; then
  echo "error: $RESOURCES does not exist; is $APP a frozen application?" >&2
  exit 1
fi

REQUIRED=(
  "panpred/server/static/index.html"
  "panpred/resources/amr_catalogue.tsv"
  "panpred/pretrained/pan_genome_reference.fa.gz"
  "panpred/pretrained/growth_models.json"
  "panpred/typingdb/manifest.json"
  "panpred/typingdb/clermont_primers.fasta"
  "panpred/typingdb/card.fa.gz"
  "panpred/typingdb/virulence.fa.gz"
  "panpred/typingdb/mlst/profiles.tsv.gz"
  "examples"
)

missing=0
for required in "${REQUIRED[@]}"; do
  if [[ ! -e "$RESOURCES/$required" ]]; then
    echo "error: $required is missing from the application bundle" >&2
    missing=1
  fi
done

count() { find "$1" -name "$2" 2>/dev/null | wc -l | tr -d ' '; }

models=$(count "$RESOURCES/panpred/pretrained" '*.panpred')
if [[ "$models" -lt 44 ]]; then
  echo "error: $models pretrained models in the bundle; expected at least 44" >&2
  missing=1
fi

loci=$(count "$RESOURCES/panpred/typingdb/mlst" '*.tfa.gz')
if [[ "$loci" -ne 7 ]]; then
  echo "error: $loci MLST loci in the bundle; expected 7" >&2
  missing=1
fi

if [[ "$missing" -ne 0 ]]; then
  echo >&2
  echo "The application would install and then fail at the feature that needs the" >&2
  echo "missing file. Add the directory to PACKAGE_DATA in packaging/panpred.spec" >&2
  echo "and to [tool.setuptools.package-data] in pyproject.toml, then rebuild." >&2
  exit 1
fi

echo "    $models models, $loci MLST loci, the panel, the databases and the examples"
