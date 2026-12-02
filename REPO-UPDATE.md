# Update an existing checkout

This directory is a complete source tree using the maintained `src/tabulairity`
layout. It has no Git history. The code baseline is the installed dev10 upload;
project metadata/docs are reconciled from reviewed dev3, and missing resources
and regression tests from the complete dev19 release. See SOURCE-PROVENANCE.md.

Copy the source into your existing checkout, then review and commit its diff.
For example, from this extracted directory, replacing the destination:

```bash
rsync -av --exclude='.git/' --exclude='dist/' --exclude='build/' --exclude='validation/' ./ /path/to/TabulAIrity/
cd /path/to/TabulAIrity
git status --short
git diff --stat
python -m pip install -e '.[dev]'
python -m pytest -q
python -m build
```

There is no `--delete`: repository history, machine config and unlisted local
files are preserved. Keep a single active package layout; an old root-level
`tabulairity/` copy can shadow `src/tabulairity` when running from the checkout.
The package includes only library source and synthetic project fixtures, not
OSIN's production configuration, credentials, outputs or collector modules.

The `.gitignore` exceptions for bundled JSON are part of the repair. Confirm
that all five restored resources appear in `git status` before committing.

To install the supplied wheel in the pipeline environment:

```bash
python -m pip install --upgrade ./dist/tabulairity-1.4.1.dev11-py3-none-any.whl
python -m pip show tabulairity
```

Restart the pipeline process after installing. Existing processes retain their
imported code. The earlier core.py overlay is no longer required: this wheel
contains the same repair as a versioned release.
