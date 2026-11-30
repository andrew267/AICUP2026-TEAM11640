"""Checks for the changed v2 submission contract, independent of model scores."""
import unittest
import pandas as pd
from aicup_assignment.final_infer_2026 import validate
from go_competition_submit import query_games

class V2SubmissionContract(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({'question_id':['pub2_q_0001'],'num_games':[1],'sgf_1':['(;SZ[19]HD[0];B[aa];W[bb])'],'color_1':['W']})
    def test_one_game_white_query(self):
        jobs,sets=query_games(self.fixture(),min_games=1,max_games=5)
        self.assertEqual(jobs[0][1],'W');self.assertEqual(len(sets[0]),1)
    def test_rank_still_rejects_one_game(self):
        with self.assertRaises(ValueError):query_games(self.fixture())
    def test_no_cross_pool_top5(self):
        q=self.fixture();names=[f'pub2_p_{i:04}' for i in range(1,6)]
        c=pd.DataFrame({'player_id':names});out=pd.DataFrame([['pub2_q_0001']+names],columns=['question_id']+[f'top_{i}' for i in range(1,6)])
        validate(out,q,c);out.loc[0,'top_1']='pub_p_0001'
        with self.assertRaises(ValueError):validate(out,q,c)
    def test_missing_question_rejected(self):
        q=self.fixture();out=pd.DataFrame(columns=['question_id']+[f'top_{i}' for i in range(1,6)])
        with self.assertRaises(ValueError):validate(out,q,pd.DataFrame({'player_id':[]}))
    def test_duplicate_top5_rejected(self):
        q=self.fixture();out=pd.DataFrame([['pub2_q_0001']+['pub2_p_0001']*5],columns=['question_id']+[f'top_{i}' for i in range(1,6)])
        with self.assertRaises(ValueError):validate(out,q,pd.DataFrame({'player_id':['pub2_p_0001']}))

if __name__=='__main__':unittest.main()
