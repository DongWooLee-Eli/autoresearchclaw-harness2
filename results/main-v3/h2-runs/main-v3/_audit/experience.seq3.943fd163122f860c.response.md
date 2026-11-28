<edits>
component: AGENTS.md
candidates: inv1; c1, dom1, dom2, c2, c3, dom3, inv2, inv3
change: inv1 replaced the general instruction to improve the final score with instructions to compare prior results and code, check the files and fixed rules, and return complete files. The other candidates retained the general instruction and added a directive to use the training-rewrite skill.
observed: inv1 finished with a best validation accuracy of 0.7785 at experiment_v2. The skill-directive candidates finished between 0.6862 and 0.7960; base runs finished between 0.7470 and 0.7879. All runs produced results. The repeated candidate groups overlap the base range, and the skill directive was accompanied by a new skill file.
verdict: confounded

component: .agents/skills/training-rewrite/SKILL.md
candidates: c1, dom1, dom2; c2, c3, dom3, inv2, inv3
change: All added guidance to compare measured candidates with their actual code, make targeted changes, and check the training and evaluation contract. The second group also instructed the agent to reserve output space, reopen and check complete files, and return every requested file.
observed: The shorter form produced best validation accuracies of 0.7765, 0.7894, and 0.7160; the longer form produced 0.7844, 0.7771, 0.6862, 0.7923, and 0.7960. Both ranges overlap the base runs’ 0.7470–0.7879, and every run produced a result. For example, dom2 ended at 0.7160 in experiment_v3, while inv3 reached 0.7960; c2’s turn 6 also shows a syntax check. The added AGENTS.md directive and the skill’s multiple instructions prevent attributing these differences to a particular instruction.
verdict: confounded
</edits>

NO_ENTRY