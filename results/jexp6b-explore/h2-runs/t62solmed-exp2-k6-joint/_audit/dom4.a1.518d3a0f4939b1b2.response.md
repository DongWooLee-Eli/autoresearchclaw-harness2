<notes>
Added `reallocate-model-footprint` and its `AGENTS.md` trigger. The skill uses the scoring code to calculate footprint by component and earlier quality margins to decide where to preserve capacity and where to cut. It checks the net savings on the same model that produces the quality score.

C3’s second footprint run peaked at rewrite 5 with 1,416 counted elements. All five subsequent cuts missed the quality floor. C2’s first footprint run recovered from a failed readout reduction by widening the readout and cutting an earlier spatial operation, lowering the feasible best from 1,846 to 1,690. DOM3’s second footprint run made the reverse trade after a failed stem reduction. It restored the stem, narrowed the readout, and lowered the feasible best from 850 to 774. These rewrites bundled changes, so the results support testing the trade as a whole. The hypothesis is that using failed cuts to guide where capacity is restored will yield more feasible reductions.

Verified the skill frontmatter, trigger, and checkpoint scope. The new rule has yet to be measured.
</notes>