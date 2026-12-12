import unittest
import numpy as np
from .core import fit, posterior, run, choose, summarize

class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for m in range(8):
            for k in range(6):
                x=[float((m>>j)&1)+k*.001 for j in range(3)]
                self.rows.append(dict(truth=m,failed=False,observations={'0':x,'1':[x[0]],'2':[x[1]],'3':[x[2]]}))
        self.model=fit(self.rows)

    def test_all_subsets_normalize(self):
        for mask in range(8):
            h={0:[0.,0.,0.]}
            h.update({j+1:[0.] for j in range(3) if mask&(1<<j)})
            p=posterior(self.model,h)
            self.assertAlmostEqual(float(p.sum()),1.)
            self.assertTrue(np.isfinite(p).all())

    def test_probe_early_stop_never_reads_bank(self):
        called=[]
        def acquire(k):
            called.append(k)
            if k:raise AssertionError('Unacquired bank access')
            return [0.,0.,0.]
        result=run(self.model,acquire,'uncertain',18.,[1,2,3])
        self.assertEqual(called,[0]);self.assertEqual(result['prediction'],0)
        self.assertEqual(result['seconds'],4.5)

    def test_budget_and_unique_acquisition(self):
        # Equal means force ambiguity, exercising acquisition rather than early stop.
        for model in self.model.values():model['means']=(np.zeros_like(model['means'])).tolist()
        for budget,expected in [(4.5,1),(9.,2),(13.5,3),(18.,4)]:
            called=[]
            def acquire(k):
                called.append(k);return [0.]* (3 if k==0 else 1)
            result=run(self.model,acquire,'fixed',budget,[3,1,2])
            self.assertEqual(called,[0,3,1,2][:expected])
            self.assertLessEqual(result['seconds'],budget)
            self.assertEqual(result['status'],'undetermined')

    def test_failure_retained(self):
        def acquire(k):raise RuntimeError('sensor failure')
        r=run(self.model,acquire,'fixed',9.,[1,2,3])
        self.assertEqual(r['status'],'physical_failure')
        self.assertEqual(r['seconds'],4.5)

    def test_selectors_differ_and_respect_remaining(self):
        probs=np.array([.04,.36,.06,.54,0.,0.,0.,0.])
        self.assertEqual(choose('suspicious',probs,[1,2,3],[1,2,3]),1)
        self.assertEqual(choose('uncertain',probs,[1,2,3],[1,2,3]),2)
        self.assertEqual(choose('suspicious',probs,[3],[1,2,3]),3)

if __name__=='__main__':unittest.main()
