# Package validation

The package was assembled from the supplied source archive, current manuscript project, v1.3 pilot archive and large-scale screening archive. The original algorithm modules and configurations were retained. Changes to the final screening runner concern output paths, replication modes, an independent formal seed, worker-count configuration and a preflight-only switch; the generation, scoring and peeling computations are unchanged.

Checks completed in the available Linux/Python environment:
- Python syntax parsing: all selected Python source files.
- Main grid planning and a reduced-size smoke execution: successful.
- Final screening import and `--verify-only`: successful, including tied-rank and blockwise replay/peeling equivalence and independent privacy-scale checks.
- Public-data plan for Communities and Crime: successful.
- Revised simulation plotting script: successful.
- Calibration trajectory plotting: successful after correcting an escaped math label.
- Public benchmark plotting: successful.
- Numerical CSV table generation: successful, including six paired real-data contrasts matching displayed manuscript values to rounding.

The fresh dependency installation, full 10-replication rerun, actual new real-data fitting, full calibration rerun, formal 300-replication execution, historical diagnostic reruns, and byte-for-byte figure comparison were not performed. The package contains source/archived inputs for these tasks. The general table script regenerates numerical summaries. The revision plotting script also writes the full public-benchmark LaTeX tables. Formal screening seed namespace is newly assigned and should be finalized with the approved protocol. Some original scripts use POSIX locking; Windows was not tested. The original data and third-party notices are retained; public redistribution permissions should be reviewed before changing repository visibility.
