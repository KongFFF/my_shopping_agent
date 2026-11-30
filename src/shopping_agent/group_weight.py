"""Public API for the reviewed whole-update token-normalized F/S weights."""
from ._weighting import make_plan, scaled_advantages


def plan(uids, shopping, response_mask, gamma=2):
    if gamma not in (1, 2, 4):
        raise ValueError('This delivery supports the evaluated gamma values: 1, 2, 4')
    return make_plan(uids, shopping, response_mask, fail_weight=1.0 / gamma)


__all__ = ['plan', 'scaled_advantages']
