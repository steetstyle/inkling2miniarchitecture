"""Compare our real-weight logits (saved by run_official.py --save-logits) with the transformers reference.

    python scripts/crosscheck_reference.py weights/ours_logits.pt
"""

import sys

import torch
from transformers import Inkling2LoopForConditionalGeneration

saved = torch.load(sys.argv[1])
ref_model = Inkling2LoopForConditionalGeneration.from_pretrained(
    "weights/Inkling-2-Mini", dtype=torch.bfloat16
).eval()
with torch.no_grad():
    ref = ref_model(input_ids=saved["ids"], use_cache=False).logits.float()
ours = saved["logits"]
diff = (ours - ref).abs()
top1 = (ours.argmax(-1) == ref.argmax(-1)).float().mean().item()
p, q = torch.log_softmax(ref, -1), torch.log_softmax(ours, -1)
kl = (p.exp() * (p - q)).sum(-1).mean().item()
print(f"positions {ours.shape[1]} | max|diff| {diff.max():.3f} | mean|diff| {diff.mean():.4f} | "
      f"top-1 agreement {top1:.3f} | KL(ref||ours) {kl:.2e}")
