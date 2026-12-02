---
name: review-feature-path
description: Choose and check changes to a model's representation or prediction head against the requested score and resource limits.
---

# Review the feature path

Trace the evaluated model from input to prediction. Mark where it mixes, summarizes, or drops information and which intermediate representations the head can use. Use the active request and scoring code to identify the objective, quality requirements, and resource limits. Compare the path with a promising or disappointing earlier rewrite using its code and measured result. If there is no earlier rewrite, use the supplied model and any baseline feedback.

Choose a structural change by naming the useful signal involved, where it is available, and where access to it is lost, delayed, or duplicated. Compare changing that route with changing the capacity of the existing stages. When early quality limits the score, consider giving the head direct access to an informative intermediate representation. When the score or feasibility depends on a resource, estimate the candidate's cost change at the affected stages and at the head, including any extra dimensions introduced at their interface. Take the cost from the definition in the request. Preserve routes that earlier feasible results support and use any observed quality margin when judging a reduction.

State which result would favor the change at a comparable training or measurement point. Keep the measurement definition fixed when comparing model changes. Use single-run results and simultaneous changes as evidence about the tested combination. Flag uncertain attribution or an unmeasured resource cost.

Check that each changed feature has the expected shape and reaches the scored prediction through the entry point. Account for state and computation on any added path under the active rules. Keep the analysis in your reasoning and return the files in the requested format.
