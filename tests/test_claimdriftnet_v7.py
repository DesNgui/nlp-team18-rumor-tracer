"""Reference isolation and padding invariants for the V7 claim detector."""
import numpy as np
import torch

from rumor_tracer.models.claimdriftnet_v7 import Attention, tensor


def test_padding_other_messages_and_claim_order_leave_logits_unchanged():
    rng = np.random.default_rng(42)
    first = rng.random((3,2,14)).astype("float32")
    second = rng.random((12,2,14)).astype("float32")
    model = Attention(28).eval()
    with torch.no_grad():
        alone = model(*tensor([first],False))
        mixed = model(*tensor([first[::-1],second],False))
    torch.testing.assert_close(alone,mixed[:2])


def test_single_reference_masks_other_reference_for_both_roles():
    bag = np.ones((2,2,14),dtype="float32")
    original,_ = tensor([bag],True)
    for ref in range(2):
        changed = bag.copy()
        changed[:,1-ref] = 5
        masked,_ = tensor([changed],True)
        torch.testing.assert_close(masked[ref],original[ref])
        assert not torch.equal(masked[1-ref], original[1-ref])
