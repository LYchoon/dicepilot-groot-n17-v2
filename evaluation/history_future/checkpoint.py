"""BC exports contain all fine-tuned parameters atop the pinned native base."""
def load_bc(policy,state):
    trainable={n for n,p in policy.named_parameters() if p.requires_grad}
    assert set(state)==trainable, {'missing_trainable':sorted(trainable-set(state)),'extra':sorted(set(state)-trainable)}
    result=policy.load_state_dict(state,strict=False)
    assert not result.unexpected_keys
    assert not (set(result.missing_keys)&trainable)

def trainable_state(policy):
    return {n:p.detach() for n,p in policy.named_parameters() if p.requires_grad}
