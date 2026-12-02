<notes>
Updated `context/harness/AGENTS.md` to guide experiment selection after a stall. Compare each attempt with the measured reference, account for inherited code, and test a plausible bottleneck that stayed fixed. Define what result would justify a follow-up before editing.

In C2’s second accuracy run, rewrites 4 and 5 missed the 0.7737 best. Rewrite 6 kept the best model and changed the optimizer and schedule, reaching 0.8261. Rewrite 7 built on that gain and reached 0.8313. In contrast, INV2’s second accuracy run peaked at rewrite 5 and spent five more rewrites on changes that left the core optimizer intact. The hypothesis is that explicitly looking for a bottleneck that survived the misses will surface a better experiment early enough to refine it.

Verified that only `AGENTS.md` changed and that it remains within the size cap. The pipeline has yet to measure the revised harness.
</notes>