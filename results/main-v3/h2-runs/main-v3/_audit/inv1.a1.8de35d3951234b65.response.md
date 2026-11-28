<notes>
Updated the `training-rewrite` skill with a bounded syntax-check fallback. In base3, turn 3, `py_compile` failed because it could not write bytecode; the agent successfully checked both files with `ast.parse` afterward. The skill now makes that recovery explicit and avoids repeating the write-dependent check.
</notes>