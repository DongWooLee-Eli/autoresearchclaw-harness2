<notes>
Updated `context/harness/AGENTS.md` to track measured results, compare two plausible changes before editing, and switch mechanisms after two comparable attempts stall. In base6’s step-minimization run, rewrites 7–9 scored 87, 86, and 86. In base4’s parameter-minimization run, rewrites 8–10 kept improving from 1,318 to 984 while clearing the accuracy threshold. The rule preserves follow-ups while they pay off and tests whether switching sooner helps stalled runs.

When the rewrite budget is known, the agent now tries a credible alternative before the last slot. Base3’s step-minimization run added a distinct feature path in rewrite 10 and improved its best from 33 to 30, with no run left to refine it.

Added a final check for complete files, changed interfaces, and the requested output. In base4’s parameter-minimization rewrite 9, the new inference conversion and its caller landed in separate files, and the reported score depended on the caller invoking the conversion before counting. The edited harness was reopened and checked against the size cap. Its effect on training scores remains to be measured.
</notes>