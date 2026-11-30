"""Episode-local frame contract. Future labels are never clamped into validity."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    history: tuple
    history_valid: tuple
    history_age_seconds: tuple
    future: tuple
    future_valid: tuple


def window(t, length, injected=None, fps=30):
    if not 0 <= t < length or fps != 30:
        raise ValueError('Expected a valid frame in a 30 Hz episode')
    if injected is not None and len(injected) != length:
        raise ValueError('Injection flags must belong to the same episode')
    history=(0,max(0,t-16),max(0,t-8),t)
    valid=(True,t>=16,t>=8,True)
    future=tuple(t+h if t+h<length else None for h in (8,16))
    # A future after an excluded injected command is not an expert-policy target.
    future_valid=tuple(index is not None and
                       (injected is None or not any(injected[t:index]))
                       for index in future)
    return Window(history,valid,tuple((i-t)/fps for i in history),future,future_valid)


if __name__=='__main__':
    first=window(0,17)
    assert first.history==(0,0,0,0)
    assert first.history_valid==(True,False,False,True)
    assert first.future==(8,16) and all(first.future_valid)
    assert window(16,40).history==(0,0,8,16)
    assert window(20,24).future==(None,None)
    flags=[False]*24
    flags[12]=True
    assert window(8,24,flags).future_valid==(False,False)
    assert window(13,40).history==(0,0,5,13)
    print('episode indexing and future masks PASS')
