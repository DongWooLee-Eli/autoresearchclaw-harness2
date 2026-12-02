---
name: reallocate-model-footprint
description: Allocate counted inference state across model components when minimizing footprint subject to a quality floor.
---

# Reallocate model footprint

Use the active request and its scoring code to determine what inference state counts and which quality measurement qualifies it. Break the reference footprint down by component on the actual evaluated predictor, after any permitted conversion. Use tensor shapes and the scoring rule to account for biases, buffers, fixed or shared state, and size changes at connected components. Use measured quality and estimated footprint separately for rejected rewrites whose reported score is a penalty.

Compare the reference with the most informative feasible reduction or failed cut. For each affected component, identify the function that changed, such as input representation, feature mixing, or readout. A missed floor makes that cut a risk. If a smaller cut would leave that same function constrained, compare restoring it and paying for it by reducing state elsewhere. Where feasible, retain the function through a cheaper representation or reuse of state. Choose the trade with the strongest evidence for lower net footprint within the quality floor. With no relevant history, use the component costs and roles to identify a promising trade and treat its effect on quality as unmeasured.

Compute the net footprint change including the cost of any restored capacity and adjustments at its interfaces. Check that the scored model still executes the function you meant to preserve and that evaluation and counting use the same predictor. Keep the training and evaluation setup comparable where possible. When several changes differ across rewrites, use the quality margin to judge the whole trade and leave the effect of each component uncertain.
