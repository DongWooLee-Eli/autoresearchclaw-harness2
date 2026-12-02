---
name: factor-model-state
description: Reduce counted model state by factoring or sharing a learned operation while preserving the features its consumers need.
---

# Factor model state

Use the active request and its scoring code to find which state counts. In the best feasible reference, identify a costly learned operation and trace what its consumers use. For a promising reduction or failed cut in the history, compare the observed quality margin and check whether the change removed features, restricted how they interact, or did both. With no relevant measurement, use the operation's shapes and consumers and treat its sensitivity to a cut as unknown.

Compare narrowing the features with factoring the operation or sharing weights across repeated uses. For the structured alternative, name which dimensions share coefficients, which keep independent coefficients, and where any required interaction across those dimensions still happens. Preserve the feature dimensions and routes that the reference supports when they can coexist with the change. If a previous sharing attempt missed a quality requirement, inspect whether it also removed a mixing or readout path before proposing more sharing. A bundled miss gives evidence about that combination. Use the observed quality margin to judge whether the structured alternative can deliver its savings within the task's limits.

Calculate the net state change from tensor shapes on the scored model. Include any new projections, biases, buffers, or materialized copies required by the replacement, using the task's accounting rule. Check that the forward path uses the compact representation and that reshaping or grouping preserves the intended feature order and connectivity. Account for extra calls and intermediate activations if they bear on a task resource limit. Treat the quality of a new factorization or sharing pattern as provisional until measured by the pipeline.
