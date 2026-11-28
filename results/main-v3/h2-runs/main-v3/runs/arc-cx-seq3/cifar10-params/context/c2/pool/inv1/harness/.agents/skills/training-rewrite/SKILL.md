---
name: training-rewrite
description: Choose and check a training-code rewrite using prior experiment results and the requested evaluation contract.
---

For a rewrite, reconcile the supplied code, fixed task rules, metric direction, and any prior run results. Compare each measured result with the exact code that produced it, including inherited files, elapsed time, and failure evidence. Use the strongest compliant measured candidate as the reference for the next change. A score from one run is noisy: when several settings changed together, do not attribute the outcome to any one of them. Prefer a targeted change with a plausible effect on the requested metric; preserve the useful parts of the reference and treat the result as a hypothesis until measured.

Before returning code, trace the data and metric through the complete files: only the permitted training partition may contribute to parameter updates; evaluation must cover the requested validation population and calculate the specified metric from the model state and evaluation timing the task requests. Check that training duration, initialization, allowed data, compute limit, and final metric output satisfy the current request. If inference combines predictions from earlier checkpoints, confirm that this is compatible with the requested final evaluation; otherwise evaluate the final trained model. Check cross-file imports and interfaces against the files actually returned or retained.

Reserve enough output space for every requested file. Before finishing, reopen the complete proposed files and check Python syntax and cross-file interfaces without training; then include each complete file in the final response in the requested format, including unchanged files when requested. A successful file write alone is not the deliverable.

If a syntax check fails because it cannot write bytecode, parse the complete proposed source with Python `ast.parse` instead; report any syntax error and fix it before returning. Do not retry the same write-dependent check.
