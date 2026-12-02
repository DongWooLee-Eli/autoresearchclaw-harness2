<edits>
component: AGENTS.md
candidates: c2, c3, c4, c5, c6, inv2, dom1, dom2, dom3, dom4, dom5, dom6, inv1, inv3, inv4, inv5, inv6
change: The byte-identical c2–c6 and inv2 harnesses replaced the generic improvement instruction with a workflow that starts from the best feasible rewrite, or the closest miss, pursues the largest credible gain, and checks the complete returned files. DOM1 replaced the generic instruction and stock stability guidance with metric-specific bottleneck analysis and a scoring-path audit. INV1 added attempt tracking, a switch after two comparable misses, and a complete-file check. DOM2 replaced the generic instruction with a trigger for `review-feature-path`. The remaining forms built on the repeated edit. DOM3 replaced stock stability recipes with parameter-group guidance. DOM4 added the `reallocate-model-footprint` trigger. DOM5 added the `train-for-compact-inference` trigger and shortened file-review guidance. DOM6 added the `factor-model-state` trigger and shortened reference-selection guidance. INV3 made stall recovery explicit by targeting a plausible bottleneck that had stayed fixed. INV4 added measured resource headroom as a basis for choosing an experiment. INV5 added a check for stages whose assumptions a promising rewrite changes. INV6 added targeted comparisons to distinguish explanations before choosing a follow-up.
observed: The six identical-harness rollouts had joint scores of 0.3735–1.2133 versus −1.0360–0.9363 for base1–base6. The rollout means overlapped on every task as well. Accuracy was 0.7985–0.8340 versus 0.7893–0.8197, counted state was 838.3–1,443.3 versus 984–1,693, and optimizer steps were 22.7–41.3 versus 30–73. All 540 rewrites in the repeated group and all 180 base rewrites returned their primary metric, including penalty results for missed floors. In inv2 parameter run 3, rewrites 8–9 went from 932 to 694 qualifying elements, and rewrite 10 missed at 0.4926. In base4 parameter rewrites 8–10, the original harness also chained qualifying reductions, from 1,318 to 984. The unchanged c1 accuracy run 1 likewise broke a plateau at rewrite 9, rising from a best of 0.7920 to 0.8244. DOM1 steps run 1 repeated rewrite 6 at rewrite 7 and tied at 75 steps. INV1 accuracy run 2 reached 0.7110 at rewrite 10 after a late residual-model change, up from its previous best of 0.7035. DOM2, DOM4, DOM5, and DOM6 read the triggered skills and produced the parameter-task sequences cited below. DOM3 accuracy run 3 rose from 0.8470 to 0.8535 at rewrite 9, while c2 accuracy run 1 also found a parameter-group optimizer change at rewrite 9 and rose from its previous best of 0.8295 to 0.8477. INV3 accuracy run 2 repeated the 0.7783 result with identical code at rewrite 7 and scored lower on rewrites 8–10. INV4 parameter run 1 moved from 1,081 to 993 qualifying elements between rewrites 8 and 10 as runtime rose from 73 to 84 seconds. INV5 steps run 1 moved from 34 to 28 steps between rewrites 7 and 8 after changing learning rates and averaging for shallow parameters with the model held fixed. INV6 accuracy run 3 rewrite 9 measured 0.8049 for the final checkpoint and 0.8022 for the snapshot ensemble in the same run. Each distinct variant had one harness rollout, and each skill shipped with an instruction-file edit.
verdict: confounded

component: .agents/skills/review-feature-path/SKILL.md
candidates: dom2
change: Added a skill for tracing which signals reach the prediction head, comparing feature routing with capacity changes, and checking the resulting shapes and scored costs.
observed: DOM2 parameter run 2 shows the agent reading the skill and checking the head’s input and output shapes. Rewrite 8 combined grouped spatial processing with inference-head conversion and reduced qualifying state from 1,337 to 1,193 elements at 0.5053 accuracy. Rewrites 9 and 10 missed the floor. The skill and its AGENTS.md trigger were tested together.
verdict: confounded

component: .agents/skills/reallocate-model-footprint/SKILL.md
candidates: dom4
change: Added a skill for counting inference state by component and using failed reductions to decide where to restore capacity and where to cut.
observed: DOM4 parameter run 2 read the skill. Rewrite 8’s narrower readout missed the floor at 0.4530. Rewrite 9 restored the wider readout and qualified at 1,462 elements. Rewrite 10 reduced an earlier convolution and changed evaluation, reaching 1,358 elements at 0.5035. The skill and its AGENTS.md trigger were tested together.
verdict: confounded

component: .agents/skills/train-for-compact-inference/SKILL.md
candidates: dom5
change: Added a skill for comparing direct reductions with training representations that convert to smaller predictors, checking conversion equivalence where applicable, and evaluating and counting the same converted model.
observed: DOM5 parameter run 2 read the skill. Rewrite 8 missed the floor at 0.4947. Rewrite 9 changed grouped convolutions and folded training branches for inference, qualifying at 1,833 elements and 0.5039 accuracy. Rewrite 10 missed again at 0.4664. The skill shipped with its AGENTS.md trigger and a shortened file-review instruction.
verdict: confounded

component: .agents/skills/factor-model-state/SKILL.md
candidates: dom6
change: Added a skill for comparing width cuts with factorization or weight sharing, tracing the feature interactions each option preserves, and checking net counted state.
observed: DOM6 parameter run 2 read the skill and qualified at 2,138 elements in rewrite 6. Rewrite 7 used convolution weights shared across stages and missed at 0.4930. Rewrites 8–10 also missed the floor. The skill shipped with its AGENTS.md trigger and shortened reference-selection guidance.
verdict: confounded
</edits>

NO_ENTRY