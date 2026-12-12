import unittest
from .core import Model, Observation, fit, units, COST
from .planning import Planner, PlanningLimit
from .evaluation import rollout, evaluate_row, summarize


def toy():
    # Probe distinguishes {0,1} from {2,3}. Each local action resolves one group.
    return Model([0,1,2,3], [.25]*4,
        {'probe': [[1,0],[1,0],[0,1],[0,1]],
         'joint5': [[1,0],[0,1],[.5,.5],[.5,.5]],
         'joint7': [[.5,.5],[.5,.5],[1,0],[0,1]]},
        {a:[[.5],[]] for a in COST})


class ScientificIntegrityTests(unittest.TestCase):
    def test_exact_finds_adaptive_branching_gain(self):
        m=toy(); p=Planner(m,.99,0.,timeout=20.)
        value,action=p.adaptive(m.prior,14)
        fixed,sequence=p.fixed(m.prior,14)
        self.assertAlmostEqual(value,1.)
        self.assertAlmostEqual(fixed,.5)
        self.assertEqual(action,'probe')
        b0=m.update(m.prior,'probe',0); b1=m.update(m.prior,'probe',1)
        self.assertEqual(p.adaptive(b0,9)[1],'joint5')
        self.assertEqual(p.adaptive(b1,9)[1],'joint7')

    def test_posterior_matches_manual_bayes(self):
        m=toy(); b=m.update(m.prior,'joint5',0)
        self.assertEqual(b,(.5,0.,.25,.25))
        self.assertAlmostEqual(sum(b),1.)

    def test_complete_state_not_one_joint_confidence(self):
        m=toy(); m.prior=(0.,.5,0.,.5)  # J5 certainly high, J7 unknown.
        r=rollout(m,lambda a:self.fail('No budget'),True,'greedy_ig',2.,.95,{})
        self.assertIsNone(r['diagnosis'])
        self.assertEqual(r['status'],'budget_exhausted')

    def test_budget_and_independent_repeats(self):
        m=toy(); calls=[]
        def acquire(a):
            calls.append(a)
            return Observation(a,(0.,0.))
        r=rollout(m,acquire,True,'depth2',9.,.99,{'seconds_penalty':0.,'timeout':20.})
        self.assertEqual(calls,['probe','joint5'])
        self.assertEqual(r['diagnosis'],0)
        self.assertEqual(r['acquisition_s'],9.)

    def test_unknown_observation_schema_rejects_private_fields(self):
        with self.assertRaises(TypeError):
            Observation('probe',(0.,0.),label=3)
        with self.assertRaises(ValueError):
            Observation('probe',(float('nan'),0.))

    def test_truth_poison_does_not_change_choices(self):
        m=toy()
        base={'seed':1,'label':0,'baseline_safe':True,'failed':None,
              'observations':{a:[{'values':[0.,0.],'safe':True}]*3 for a in COST}}
        a=evaluate_row(m,base,'depth2',9.,.99,{'seconds_penalty':0.,'timeout':20.})
        b=evaluate_row(m,{**base,'seed':999,'label':3,'damping':[999,999]},'depth2',9.,.99,{'seconds_penalty':0.,'timeout':20.})
        self.assertEqual(a['steps'],b['steps']); self.assertEqual(a['diagnosis'],b['diagnosis'])
        self.assertNotEqual(a['correct'],b['correct'])

    def test_training_split_isolation(self):
        with self.assertRaises(ValueError):
            fit([{'split':'test'}])

    def test_search_limit_not_called_exact(self):
        m=toy(); p=Planner(m,.99,max_nodes=1)
        with self.assertRaises(PlanningLimit):
            p.adaptive(m.prior,14)
        r=rollout(m,lambda a:self.fail('Must not execute'),True,'exact',9.,.99,{'max_nodes':1})
        self.assertEqual(r['status'],'planning_limit')
        self.assertIsNone(r['diagnosis'])

    def test_abstention_stays_in_denominator(self):
        m=toy()
        r=rollout(m,lambda a:None,True,'rule',2.,.95,{})
        r.update(truth=0,correct=False)
        s=summarize([r])
        self.assertEqual(s['abstention_rate'],1.)
        self.assertIsNone(s['accuracy_given_declaration'])
        self.assertEqual(s['confusion_rows_truth_columns_prediction_plus_abstain'][0][4],1)

    def test_fractional_cost_validation(self):
        self.assertEqual(units(13.5),27)
        for b in (1.,2.1):
            with self.assertRaises(ValueError): units(b)

    def test_fixed_plan_is_independent_of_real_observations(self):
        m=toy(); p=Planner(m,.99,0.,timeout=20.)
        _,sequence=p.fixed(m.prior,14)
        # Same fixed plan has same second action for both probe outcomes.
        self.assertEqual(len(sequence),2)
        first_outcomes=[m.update(m.prior,sequence[0],y) for y in range(2)]
        self.assertNotEqual(first_outcomes[0],first_outcomes[1])
        self.assertIn(sequence[1],COST)

    def test_reset_noise_streams_distinct(self):
        from .physical import reset_seed
        seeds=[reset_seed(s,a,r) for s in (1,2) for a in COST for r in range(8)]
        self.assertEqual(len(seeds),len(set(seeds)))


if __name__=='__main__': unittest.main()
