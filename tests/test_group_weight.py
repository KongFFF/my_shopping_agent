import sys
from pathlib import Path
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from shopping_agent.group_weight import plan, scaled_advantages


class GroupWeightTests(unittest.TestCase):
    def fixture(self, kind='FS'):
        uids = ['f'] * 4 + ['s'] * 4
        info = []
        for i in range(8):
            success = kind[i // 4] == 'S' and i % 4 == 0
            info.append({'task_id': i // 4, 'reward_valid': True, 'reward_version': 'shopsimulator-reward-v3',
                         'reward': {'purchase_success': success, 'terminal_utility': float(i % 4)}})
        mask = torch.tensor([[1., 0, 0]] * 4 + [[1., 1, 1]] * 4)
        return uids, info, mask

    def test_identity_and_homogeneous_cancellation(self):
        for composition in ['FF', 'FS', 'SS']:
            for gamma in [1, 2, 4]:
                c, _ = plan(*self.fixture(composition), gamma=gamma)
                if gamma == 1 or composition != 'FS':
                    torch.testing.assert_close(c, torch.ones(8, dtype=torch.float64))

    def test_global_token_denominator_and_uid_reordering(self):
        uid, info, mask = self.fixture()
        c, _ = plan(uid, info, mask, gamma=2)
        expected = torch.tensor([4/7] * 4 + [8/7] * 4, dtype=torch.float64)
        torch.testing.assert_close(c, expected)
        order = [4, 0, 6, 2, 1, 7, 3, 5]
        reordered, _ = plan([uid[i] for i in order], [info[i] for i in order], mask[order], gamma=2)
        torch.testing.assert_close(reordered, expected[order])

    def test_clipped_loss_gradient_and_microbatch_accumulation(self):
        uid, info, mask = self.fixture()
        mask = mask.double()
        coeff, _ = plan(uid, info, mask, gamma=2)
        advantage = torch.tensor([[-2., 1., 3.], [-1., 2., 1.], [1., -2., 1.], [2., -1., 1.]] * 2, dtype=torch.float64)
        weighted = scaled_advantages(advantage, coeff)
        theta = torch.tensor(0.15, dtype=torch.float64, requires_grad=True)
        features = torch.linspace(-2, 2, 24, dtype=torch.float64).reshape(8, 3)
        def token_loss(a):
            ratio = torch.exp(theta * features)
            return -torch.minimum(ratio * a, torch.clamp(ratio, .8, 1.2) * a)
        actual = (token_loss(weighted) * mask).sum() / mask.sum()
        raw = torch.tensor([.5] * 4 + [1.] * 4).double().unsqueeze(1)
        expected = (token_loss(advantage) * raw * mask).sum() / (raw * mask).sum()
        ga = torch.autograd.grad(actual, theta, retain_graph=True)[0]
        ge = torch.autograd.grad(expected, theta, retain_graph=True)[0]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(ga, ge)
        micro = sum((token_loss(weighted)[i:i+2] * mask[i:i+2]).sum() / mask.sum() for i in range(0, 8, 2))
        gm = torch.autograd.grad(micro, theta)[0]
        torch.testing.assert_close(gm, ge)

    def test_invalid_group_rejected(self):
        uid, info, mask = self.fixture()
        with self.assertRaises(ValueError): plan(['same'] * 8, info, mask)
        with self.assertRaises(ValueError): plan(uid, info, mask, gamma=3)
        mask[0] = 0
        with self.assertRaises(ValueError): plan(uid, info, mask)


if __name__ == '__main__': unittest.main()
