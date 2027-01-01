"""Original regression checks, converted from pytest functions to unittest."""
import unittest
from src.similarity import search,matrix
from src.data_loader import load

class SimilarityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df,cls.pairs=load()
        cls.q=cls.df.loc[1].title+" "+cls.df.loc[1].description
    def test_rank(self):
        self.assertEqual(search(self.df,self.q).index[0],1)
    def test_threshold(self):
        self.assertTrue(search(self.df,"unknownword",0.1).empty)
    def test_self(self):
        self.assertNotIn(1,search(self.df,self.q,exclude=1).index)
    def test_empty(self):
        with self.assertRaises(ValueError):search(self.df,"")
    def test_shape(self):
        self.assertEqual(matrix(self.df,[self.q,self.q]).shape,(2,len(self.df)))
    def test_split(self):
        self.assertFalse(set(self.pairs.issue_a)&set(self.pairs.issue_b))
