import unittest
from .audit import ceiling,group

class CeilingTests(unittest.TestCase):
    def test_individually_confirmable_not_jointly_feasible(self):
        r=ceiling([[1,1],[2,2],[4,4]])
        self.assertEqual(r['target'],7)
        self.assertFalse(r['feasible'])
        self.assertEqual(r['minimum_missing'],2)

    def test_simultaneous_profile_finds_all(self):
        r=ceiling([[1,1],[2,2],[3,3]])
        self.assertTrue(r['feasible']);self.assertTrue(r['same_profile_feasible'])
        self.assertEqual(r['witness'],[2,2])

    def test_mixed_pair_only(self):
        r=ceiling([[3,1],[2,3]])
        self.assertEqual(r['target'],3);self.assertEqual(r['witness'],[0,1])
        self.assertTrue(r['feasible']);self.assertFalse(r['same_profile_feasible'])

    def test_empty_not_a_success(self):
        r=ceiling([[0,0],[1,0]])
        self.assertEqual(r['target'],0);self.assertFalse(r['feasible'])
        self.assertEqual(r['feasible_pairs'],0)

    def test_failure_empty_and_missed_separate(self):
        rows=[dict(target=None,complete={'raw':False}),dict(target=0,complete={'raw':False}),
              dict(target=3,feasible=True,same_profile_feasible=True,complete={'raw':False}),
              dict(target=7,feasible=False,same_profile_feasible=False,complete={'raw':False})]
        s=group(rows,['raw']);self.assertEqual(s['failed'],1);self.assertEqual(s['empty'],1)
        self.assertEqual(s['feasible'],1);self.assertEqual(s['infeasible'],1)
        self.assertEqual(s['methods']['raw']['feasible_but_missed'],1)

if __name__=='__main__':unittest.main()
