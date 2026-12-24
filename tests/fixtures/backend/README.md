# Expected output of the Hopsworks backend

The SQL generator of this library is a port of the one in the Hopsworks backend.
These files are that backend's own expected output, copied unchanged, and the
tests compare the port against them.

| Directory | Content | Source |
|---|---|---|
| `offline/` | Spark and DuckDB statements for collect and aggregate under a point-in-time join, one statement per file | hopsworks-ee, `hopsworks-common/src/test/resources/x2/`, commit 82994764a9569abd5227aaf2b420dd57ec253c21 |
| `online/` | Online serving statements per feature view, with the input metadata of each case; some cases are refusals. `manifest.json` lists the files with their checksums | rondb, `tools/rondb-cli/internal/fsq/testdata/hopsworks_golden/`, commit 2052f9e3f30dc8507db23d44a291eac2ccc63e0d, exported by hopsworks-ee's `HopsworksGoldenDump` |

Expected strings taken from the backend's Java tests are written into the
Python tests that use them, each with its source file and line.
