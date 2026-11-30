import unittest
import numpy as np
import pandas as pd
from go_rank_samecolor import samecolor_episode
from go_competition_submit import predict_rank

class SameColorProtocol(unittest.TestCase):
    def test_sampling_respects_color_size_and_handicap(self):
        rows=[];hd=[]
        for pid,counts,h in [('valid',[12,9],0),('short',[3,3],0),('handicap',[12,12],2)]:
            for color,n in zip(['B','W'],counts):
                for _ in range(n):rows.append(dict(player_id=pid,color=color,rank='2D',partition=1));hd.append(h)
        df=pd.DataFrame(rows);hd=np.array(hd);e=samecolor_episode(df,hd,1,42)
        self.assertEqual(e['names'],['valid']);self.assertEqual(set(e['excluded']),{'short','handicap'})
        for ids in e['query']:
            self.assertIn(len(ids),[5,10,15,20]);self.assertEqual(df.iloc[ids].color.nunique(),1)
            self.assertTrue((hd[ids]<=1).all());self.assertEqual(len(set(ids)),len(ids))
    def test_rank_rejects_mixed_colors_before_extraction(self):
        row=dict(question_id='pub_q_0001',num_games=5)
        for i in range(1,6):row[f'sgf_{i}']='(;SZ[19];B[dd];W[pp])';row[f'color_{i}']='B' if i==1 else 'W'
        with self.assertRaisesRegex(ValueError,'same target color'):predict_rank(pd.DataFrame([row]),{},1,'public')
    def test_rank_rejects_unsupported_count(self):
        with self.assertRaisesRegex(ValueError,'5/10/15/20'):predict_rank(pd.DataFrame([dict(question_id='q',num_games=7)]),{},1,'public')

if __name__=='__main__':unittest.main()
