An automated loop gets the starting code in main.py and model.py, asks a coding agent to rewrite it up to 3 times, runs each version once and keeps the best. Each request to the agent reads:

Rewrite request for the training code below.
Return the improved files using ```filename:xxx.py format for each file. The entry point must stay main.py.
Primary metric key: steps
Metric direction: minimize
Task: Minimizing the number of optimizer steps needed to reach 50% validation accuracy on a 5,000-image CIFAR-10 subset

FIXED TASK RULES (never change):
- Data: torchvision.datasets.CIFAR10(root='@AGI_ROOT@/agi-harness2/cifar10/data', train=True, download=False). The path /opt/datasets does not exist; never use it.
- Split: random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)) -> train 5,000 / val 10,000 / rest unused.
- Never load or use the official test set (train=False).
- At most 10 epochs over the 5,000 training images.
- Never train on validation images. No pretrained weights, no external data.
- main.py performs ONE training run and must finish within 5 minutes on one RTX 3090.
- Each optimizer step uses at most 64 training images (no larger batches, no gradient accumulation across batches).
- Score (lower is better): the number of optimizer steps taken at the moment val_acc on all 10,000 validation images is first measured >= 0.50; training stops there. You may choose how often to measure. If the threshold is never reached the score is 1000000000.
- Keep the last two printed lines exactly as in the current main.py: 'val_acc: <value>' then 'steps: <score>'.
WHAT YOU MAY CHANGE: anything else - model architecture, optimizer, learning-rate schedule, augmentation, regularization, initialization, how often validation is measured.
The returned code must not use subprocess, os.system, eval, exec, or any network/shell calls.
Commands you run yourself are for short checks only (well under a minute each). Never train models yourself to compare settings: the pipeline runs the returned code and measures it.

