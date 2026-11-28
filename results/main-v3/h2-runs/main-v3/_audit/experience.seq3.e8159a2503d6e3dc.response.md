<edits>
component: .agents/skills/training-rewrite/SKILL.md
candidates: inv1
change: Added a fallback directing the agent to parse complete Python source with `ast.parse` if a syntax check cannot write bytecode, fix any syntax error, and avoid repeating the write-dependent check.
observed: In inv1, the agent used `ast.parse` directly during its rewrite checks; the rollout does not show a bytecode permission failure triggering the fallback. Its third rewrite missed the accuracy constraint at 0.4931, leaving a best score of 16,221 parameters from rewrite 2. In base3, the unmodified harness encountered a bytecode permission error and recovered with `ast.parse`; its third rewrite scored 6,912 parameters at 0.5417 accuracy. These single-run outcomes do not establish that the fallback caused the score difference or improved recovery.
verdict: confounded
</edits>

NO_ENTRY