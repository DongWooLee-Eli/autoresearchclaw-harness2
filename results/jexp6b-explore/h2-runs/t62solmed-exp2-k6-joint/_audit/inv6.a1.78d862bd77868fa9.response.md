<notes>
Updated `context/harness/AGENTS.md` so that when two plausible explanations suggest different next rewrites, the agent looks for a comparison that can distinguish them. If existing measurements are insufficient, it can gather one targeted comparison alongside a score-improving attempt, within the task’s limits and output contract.

In C3’s third steps run, rewrites 5–6 improved the headline score by one update, while accuracy at update 10 rose from 0.3509 to 0.3867. Rewrite 7 kept the model, changed the optimizer schedule and evaluation cadence, and reached the threshold in 15 updates. In INV5’s first accuracy run, rewrite 8’s same-run comparison showed that the final weights slightly outscored the averaged weights. Rewrite 9 dropped averaging and also changed the batch size and optimizer settings, leaving the effect of dropping averaging unclear.

The hypothesis is that using matched measurements to choose the next edit will help the agent build on promising changes and spend fewer rewrites on ambiguous follow-ups. I verified that `AGENTS.md` is the only changed component and remains under the size cap. The effect on scores awaits pipeline measurement.
</notes>