import unittest
from .core import replay, targets, aggregate, best_fixed_pair

class EvidenceTests(unittest.TestCase):
    def run_rule(self,masks,method='raw',budget=31.5):
        accessed=[]
        def acquire(i,k):
            self.assertNotIn((i,k),accessed)
            accessed.append((i,k));return masks[i][k]
        result=replay(acquire,[3.,2.,1.],method,budget,[0.,0.,0.],[1.,1.,1.])
        return result,accessed

    def test_find_one_is_not_find_all(self):
        masks=[[1,1],[2,2],[4,4]]+[[0,0]]*22
        result,_=self.run_rule(masks,budget=13.5)
        self.assertEqual(result['confirmed'],1)
        self.assertEqual(targets(masks),7)
        self.assertEqual(result['status'],'budget_exhausted')

    def test_continue_after_first_confirmation(self):
        masks=[[1,1],[2,2],[4,4]]+[[0,0]]*22
        result,accessed=self.run_rule(masks)
        self.assertEqual(result['confirmed'],7)
        self.assertEqual(result['seconds'],31.5)
        self.assertEqual(len(accessed),6)

    def test_no_hidden_target_stop(self):
        masks=[[1,1],[0,0],[0,0]]+[[0,0]]*22
        result,accessed=self.run_rule(masks)
        self.assertEqual(targets(masks),1)
        self.assertEqual(result['seconds'],31.5)
        self.assertEqual(len(accessed),6)  # Cannot know after first pair that target is only J5.

    def test_two_independent_slots_required(self):
        masks=[[1,0],[0,0],[0,0]]+[[0,0]]*22
        result,_=self.run_rule(masks)
        self.assertEqual(result['confirmed'],0)
        self.assertEqual(targets(masks),0)

    def test_mixed_pair_reference(self):
        masks=[[1,0],[0,1],[0,0]]+[[0,0]]*22
        self.assertEqual(targets(masks),1)
        pair=best_fixed_pair([dict(masks=masks)],'all')
        self.assertEqual(pair,(0,1))

    def test_empty_and_failure_not_counted_as_success(self):
        rows=[dict(target=t,confirmed=c,seconds=s,planning_seconds=0.) for t,c,s in [(0,0,13.5),(None,0,None),(3,1,13.5),(3,3,13.5)]]
        result=aggregate(rows)
        self.assertEqual(result['complete_count'],1)
        self.assertEqual(result['complete_over_all'],.25)
        self.assertEqual(result['complete_given_nonempty'],.5)
        self.assertEqual(result['failed_cases'],1)
        self.assertEqual(result['empty_target_cases'],1)
        self.assertEqual(result['timing_available_cases'],3)

    def test_same_probe_with_different_unacquired_bank_same_first_choice(self):
        for extra in (0,7):
            masks=[[1,1],[extra,extra],[extra,extra]]+[[extra,extra]]*22
            _,accessed=self.run_rule(masks,budget=13.5)
            self.assertEqual(accessed,[(0,0),(0,1)])

if __name__=='__main__':unittest.main()
