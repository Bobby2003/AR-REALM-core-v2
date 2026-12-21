"""Deterministic causal tracking tests. No GPU, assets, or known scene poses."""
import unittest
import cv2
import numpy as np

from objects_rt import ObjectTracker


class ObjectTests(unittest.TestCase):
    def setUp(self):
        self.K=[420.,420.,319.5,239.5,640,480]
        self.rgb=np.full((480,640,3),186,'B')
        self.depth=np.zeros((480,640),'H')
        self.ids=np.zeros((240,320),'B')
        self.eye=np.eye(4,dtype='f')
        self.s=ObjectTracker(self.K)

    def desk(self):
        h,w=self.depth.shape
        y,x=np.indices((h,w))
        z=.31*self.K[1]/np.maximum(y-self.K[3],1)
        inside=(z<1.85)&(z>.78)&(abs((x-self.K[2])*z/self.K[0])<.56)
        self.depth[inside]=(1000*z[inside]).astype('H')
        self.ids[inside[::2,::2]]=33

    def window(self):
        self.depth.fill(2300)
        self.rgb.fill(43)
        self.rgb[84:382,148:490]=210
        self.depth[84:382,148:490]=0
        self.ids[42:191,74:245]=8

    def frame(self,i,**kwargs):
        return self.s.update(self.rgb,self.depth,self.eye,self.ids,i,**kwargs)

    def test_rotated_world_and_start_index(self):
        self.desk()
        trans=self.eye.copy()
        trans[:3,:3]=cv2.Rodrigues(np.float32([1.1,-.55,.38]))[0]
        trans[:3,3]=[2.5,-4.7,1.]
        other=ObjectTracker(self.K)
        for i in [0,3,4,7]:
            base,_=self.frame(i)
            shifted,_=other.update(self.rgb,self.depth,trans,self.ids,i+700)
        a,b=base['anchors']['desk'],shifted['anchors']['desk']
        for key in ['center','up','right']:
            result=trans[:3,:3]@a[key]
            if key=='center':
                result+=trans[:3,3]
            np.testing.assert_allclose(result,b[key],atol=.015)
        np.testing.assert_allclose(a['size'],b['size'],atol=.015)

    def test_reset_and_bad_tracking(self):
        self.desk()
        self.assertFalse(self.frame(1)[0]['anchors'])
        self.assertIn('desk',self.frame(2)[0]['anchors'])
        self.assertFalse(self.frame(3,reset=True)[0]['anchors'])
        self.assertIn('desk',self.frame(4)[0]['anchors'])
        self.assertFalse(self.frame(5,good=False)[1].any())
        self.assertFalse(self.s.tracks)
        self.assertFalse(self.frame(6)[0]['anchors'])
        self.assertIn('desk',self.frame(7)[0]['anchors'])
        self.eye[0,3]=1.5
        self.assertFalse(self.frame(8)[1].any())
        self.assertFalse(self.frame(1)[1].any())

    def test_no_stale_mask_and_scene_change(self):
        self.window()
        self.frame(1)
        tracked,mask=self.frame(2)
        self.assertIn('window',tracked['anchors'])
        self.assertTrue(mask.any())
        self.ids.fill(0)
        self.assertFalse(self.frame(3)[1].any())
        self.depth.fill(4500)
        self.rgb.fill(250)
        changed,mask=self.frame(4)
        self.assertGreater(changed['generation'],tracked['generation'])
        self.assertFalse(mask.any())

    def test_no_hallucinated_objects(self):
        self.desk()
        for label in (0,11,88,149):
            self.ids.fill(label)
            self.assertFalse(self.frame(label)[1].any())
        self.depth.fill(0)
        for label in (33,19,75,8,98):
            self.ids.fill(label)
            for i in range(3):
                self.assertFalse(self.frame(i)[1].any())

    def test_desk_needs_horizontal_geometry(self):
        self.depth.fill(1300)
        self.ids.fill(33)
        for i in range(5):
            self.assertFalse(self.frame(i)[1].any())

    def test_pitched_start_can_recover(self):
        self.desk()
        self.s.up=np.float32([.58,-.8146,0])
        self.s.gravity_samples=5
        for i in range(6):
            data,_=self.frame(i)
        np.testing.assert_allclose(data['up'],[0,-1,0],atol=.02)
        self.assertIn('desk',data['anchors'])

    def test_cup_needs_table_support(self):
        self.ids[70:90,120:135]=98
        self.rgb[140:180,240:270]=[0,30,105]
        self.depth[140:180,240:270]=1200
        for i in range(5):
            self.assertNotIn('cup',self.frame(i)[0]['anchors'])

    def test_foreground_kept_and_track_expires(self):
        self.desk()
        self.depth[356:380,318:360]=520
        self.frame(0)
        info,mask=self.frame(1)
        self.assertIn('desk',info['anchors'])
        self.assertFalse(mask[178:190,159:180].any())
        self.ids.fill(0)
        for i in range(2,14):
            self.assertFalse(self.frame(i)[1].any())
        self.assertFalse(self.s.tracks)

    def test_shallow_keyboard_rows(self):
        self.desk()
        self.rgb[330:395:8,255:386]=100
        self.rgb[331:396:8,255:386]=100
        self.frame(40)
        a,m=self.frame(41)
        self.assertIn('desk',a['anchors'])
        self.assertFalse(m[170:193,140:185].any())
        self.assertGreater(np.count_nonzero(m==1),900)


if __name__=='__main__':
    unittest.main()
