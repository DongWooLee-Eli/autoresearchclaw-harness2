---
name: train-for-compact-inference
description: Preserve useful training behavior while reducing the inference state counted by the task.
---

# Train for compact inference

Use the active request to establish whether training and inference can use different representations. Trace the reference from the last permitted training update through any state selection or conversion to the predictor that produces the quality score. Use the scoring code specified by the request to identify counted state. Calculate the net change in that state, including new tensors, buffers, and changes at adjacent layers.

Compare a direct reduction with a design that preserves a useful training operation and yields a smaller predictor. Identify what the operation does for learning and how the scored predictor will express its effect. If the operation becomes redundant in evaluation mode, derive the replacement from the trained state and check the conditions for equivalence. If conversion discards learned capacity, use a recorded quality margin or failed direct cut to judge the risk. When recovery is allowed, reserve part of the existing training budget for the reduced model to adapt. Check that post-conversion updates reach the intended parameters and that optimizer state still matches them. Use only the evidence available to judge whether the expected savings are worth the risk.

For a derivation that preserves predictions, compare the original and converted outputs on the same representative inputs in evaluation mode using a short forward-only check when practical. Check the invariant the scoring function needs, within numerical tolerance. For a lossy change, leave quality provisional until the pipeline measures the compact predictor. Confirm that evaluation and counting use that same predictor, that anything removed is absent from its inference path, and that all state it still uses is included as required. Keep the task's output contract.
