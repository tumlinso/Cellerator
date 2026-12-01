# Offline source fixture

The snapshot contains invented source assertions and a synthetic TAL1-like
complex. It exercises the raw input formats with two species, conflicting
modes, an unclassified citation, repeated partners, numeric Reactome aliases,
nested alternative sets, and verbatim evidence notes. The fixture source URLs identify synthetic
records. The live source check uses the two official TRRUST releases and the
Reactome `R-HSA-8956524` closure instead.

Payload filenames are SHA-256 digests of their exact bytes. Git preserves the
bytes of each `.data` file, including the CRLF and terminal line edge cases in
the human TSV.
