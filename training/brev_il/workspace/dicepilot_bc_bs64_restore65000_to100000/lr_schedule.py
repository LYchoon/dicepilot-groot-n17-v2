"""Continue the original cosine without a learning-rate jump at extension."""
import math


def scale(step, budget):
    restart = budget.get('lr_restart')
    if restart and step >= restart['anchor_step']:
        anchor = restart['anchor_step']
        warmup_end = anchor + restart['warmup_steps']
        initial = .5 + .5 * math.cos(math.pi * (anchor-500)/(restart['previous_total_steps']-500))
        peak = restart['peak_scale']
        if step <= warmup_end:
            return initial + (peak-initial) * (step-anchor)/restart['warmup_steps']
        progress = min(1., (step-warmup_end)/(budget['total_steps']-warmup_end))
        return peak * (.5 + .5 * math.cos(math.pi * progress))
    extension = budget.get('schedule_extension')
    if extension and step >= extension['anchor_step']:
        anchor = extension['anchor_step']
        previous = .5 + .5 * math.cos(math.pi * (anchor-500)/(extension['previous_total_steps']-500))
        progress = min(1., (step-anchor)/(budget['total_steps']-anchor))
        return previous * (.5 + .5 * math.cos(math.pi * progress))
    total = extension['previous_total_steps'] if extension else budget['total_steps']
    return min(1, (step+1)/500) * (.5 + .5*math.cos(math.pi*max(0, step-500)/(total-500)))


if __name__ == '__main__':
    old = {'total_steps':120000}
    new = {'total_steps':250000, 'schedule_extension':{'anchor_step':70000,'previous_total_steps':120000}}
    assert scale(70000, old) == scale(70000, new)
    assert scale(120000, new) > 0 and scale(250000, new) == 0
    assert all(scale(s+1,new) <= scale(s,new) for s in range(70000,250000))
    print('Continuous at 70000; positive at 120000; monotone to zero at 250000')
