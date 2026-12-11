"""Independent checks of joint component likelihoods, GAE, and frozen moments."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import torch
from herd.policy import ActorCritic,Normalizer,generalized_advantage,to_torch


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_one_component_is_one_gaussian_not_25_independent_actions(self):
        torch.manual_seed(0)
        model=ActorCritic(14).eval()
        matrix=np.zeros((1,25,25),np.float32);matrix[0,0,:]=1/25
        active=np.zeros((1,25),bool);active[:,0]=True
        obs=to_torch({"cells":np.zeros((1,25,23),np.float32),"global":np.zeros((1,14),np.float32),
                      "groups":np.zeros((1,25),np.int64),"occupied":np.ones((1,25),bool),
                      "group_matrix":matrix,"group_occupied":active,"group_actuator":active},"cpu")
        with torch.no_grad():
            _,means,_,_=model(obs,deterministic=True)
            actions=torch.zeros_like(means)
            _,_,logp,_=model(obs,actions=actions)
            expected=torch.distributions.Normal(means[0,0],.2).log_prob(actions[0,0])
            torch.testing.assert_close(logp[0],expected)
            actions[:,1:]=100
            _,_,changed,_=model(obs,actions=actions)
            torch.testing.assert_close(logp,changed)

    def test_termination_never_bootstraps_from_reset_or_new_design(self):
        rewards=torch.tensor([[1.],[2.]])
        values=torch.tensor([[.1],[.2]])
        next_values=torch.tensor([[.2],[100.]])
        done=torch.tensor([[False],[True]])
        advantage,returns=generalized_advantage(rewards,values,next_values,done,gamma=1,lam=1)
        torch.testing.assert_close(returns,torch.tensor([[3.],[2.]]))
        torch.testing.assert_close(advantage,torch.tensor([[2.9],[1.8]]))

    def test_normalizer_checkpoint_roundtrip_and_eval_freeze(self):
        rng=np.random.default_rng(0)
        obs={"cells":rng.normal(size=(4,25,23)).astype(np.float32),
             "global":rng.normal(size=(4,14)).astype(np.float32)}
        norm=Normalizer(14)
        norm.observations(obs,update=True)
        count=norm.cells.count
        first=norm.observations(obs,update=False)
        self.assertEqual(count,norm.cells.count)
        restored=Normalizer(14);restored.load(norm.state())
        second=restored.observations(obs,update=False)
        for key in first:
            np.testing.assert_array_equal(first[key],second[key])

    def test_paired_methods_can_start_from_identical_weights(self):
        torch.manual_seed(12);first=ActorCritic(14).fingerprint()
        torch.manual_seed(12);second=ActorCritic(14).fingerprint()
        self.assertEqual(first,second)


if __name__=="__main__":
    unittest.main()
