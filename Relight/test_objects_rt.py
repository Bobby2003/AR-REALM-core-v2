"""Deterministic causal tracking tests. No GPU, assets, or known scene poses."""
import unittest
from unittest.mock import patch
from pathlib import Path
import json
import os
import tempfile
import threading
import cv2
import numpy as np

from objects_rt import ObjectTracker, robust_center


class ObjectTests(unittest.TestCase):
    def setUp(self):
        self.K=[420.,420.,319.5,239.5,640,480]
        self.rgb=np.full((480,640,3),186,'B')
        self.depth=np.zeros((480,640),'H')
        self.ids=np.zeros((240,320),'B')
        self.eye=np.eye(4,dtype='f')
        self.s=ObjectTracker(self.K)

    def desk(self, level=.31):
        h,w=self.depth.shape
        y,x=np.indices((h,w))
        z=level*self.K[1]/np.maximum(y-self.K[3],1)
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

    def test_rejected_desk_cannot_perturb_window_samples(self):
        self.window()
        # An imperfect rim makes changes in the RANSAC samples observable.
        rng=np.random.default_rng(1)
        rim=rng.normal(2300,15,(480,400)).astype('H')
        self.depth[:,120:520]=np.where(self.depth[:,120:520]>0,rim,0)
        extra=self.ids.copy()
        extra[40:190,10:55]=33  # Vertical wall. Rejected as a tabletop.
        other=ObjectTracker(self.K)
        for seq in range(3):
            base,mask=self.frame(seq)
            noisy,other_mask=other.update(self.rgb,self.depth,self.eye,extra,seq)
            self.assertEqual(base,noisy)
            np.testing.assert_array_equal(mask,other_mask)
        self.assertEqual(set(base['anchors']),{'window'})
        self.frame(0,reset=True)
        self.frame(1)
        self.assertEqual(self.frame(2)[0],dict(base,generation=base['generation']+1))

    def chair_view(self,rise,lateral=0):
        # Vertical backrest and a horizontal seat in the same world frame.
        y,x=np.indices(self.depth.shape)
        u,v=(x-self.K[2])/self.K[0],(y-self.K[3])/self.K[1]
        back=(abs(u*1.5-lateral)<.23)&(v*1.5>=rise-.18)&(v*1.5<rise+.30)
        z=(rise+.30)/np.maximum(v,.01)
        seat=(z>1.02)&(z<=1.5)&(abs(z*u-lateral)<.23)
        self.depth[:]=np.rint(1000*np.where(back,1.5,np.where(seat,z,0))).astype('H')
        self.ids[:]=75*(self.depth[::2,::2]>0)
        self.rgb.fill(90)
        self.eye[1,3]=-rise

    def arm_view(self,sign=1,*,post=True,background=True):
        # A dark pad over a measured side post. The room behind the
        # chair is visible, except for a localized depth dropout.
        self.chair_view(.20)
        if background:
            self.depth[self.depth==0]=2600
        y,x=np.indices(self.depth.shape)
        u=(x-self.K[2])*sign/self.K[0]
        v=(y-self.K[3])/self.K[1]
        z=.30/np.maximum(v,.01)
        pad=(abs(z*u-.266)<.037)&(z>1.165)&(z<1.425)
        leg=(abs(u*1.33-.258)<.032)&(v*1.33>=.30)&(v*1.33<.49)&~pad
        self.depth[pad]=0
        self.ids[pad[::2,::2]]=75
        if post:
            self.depth[leg]=1330
            self.ids[leg[::2,::2]]=75
        return pad,leg

    def test_arm_support_and_bounded_depth_gap_on_either_side(self):
        for sign in (-1,1):
            with self.subTest(sign=sign):
                pad,leg=self.arm_view(sign)
                original=self.depth.copy()
                self.assertNotIn('chair',self.frame(0,reset=True)[0]['anchors'])
                info,mask=self.frame(1)
                chair=info['anchors']['chair']
                self.assertAlmostEqual(chair['armHeight'],.19)
                self.assertGreater((mask[pad[::2,::2]]==2).mean(),.60)
                self.assertGreater((mask[leg[::2,::2]]==2).mean(),.80)
                self.assertFalse(np.any((mask==2)&(self.depth[::2,::2]==2600)))
                np.testing.assert_array_equal(self.depth,original)
                # A newly visible foreground must immediately stop projection.
                self.depth[pad]=750
                info,mask=self.frame(2)
                self.assertNotIn('armHeight',info['anchors']['chair'])
                self.assertFalse((mask[pad[::2,::2]]==2).any())

    def test_arm_gap_needs_support_and_cannot_paint_protected_pixels(self):
        for case in ('no_post','open','person','bright','far','subpixel'):
            with self.subTest(case=case):
                pad,_=self.arm_view(post=case!='no_post',background=case!='open')
                if case=='person':
                    self.ids[pad[::2,::2]]=12
                if case=='bright':
                    self.rgb[pad]=220
                if case=='far':
                    self.depth[pad]=4990
                if case=='subpixel':
                    self.depth[1::2,1::2][pad[::2,::2]]=750
                self.frame(0,reset=True)
                info,mask=self.frame(1)
                self.assertNotIn('armHeight',info['anchors']['chair'])
                self.assertFalse((mask[pad[::2,::2]]==2).any())

    def test_model_override_uses_visible_side_without_moving_fabric(self):
        for lateral in (-1.,1.):
            self.chair_view(0,lateral)
            for i in range(4):
                info,mask=self.frame(i,reset=i==0)
            anchor=info['anchors']['chair']
            model=anchor['model']
            self.assertIsNotNone(model)
            self.assertLess(abs(model['center'][0]-lateral),abs(anchor['center'][0]-lateral))
            self.assertGreaterEqual(model['size'][0],anchor['size'][0])
            self.assertTrue((mask==2).any())
            self.assertEqual(json.loads(json.dumps(info,allow_nan=False)),info)

    def test_unresolved_side_fragment_disables_model_only(self):
        self.chair_view(0,1.)
        for i in range(4):
            info,mask=self.frame(i)
        self.assertIn('chair',info['anchors'])
        old=mask.copy()
        narrow=self.ids==75
        narrow[:,:-6]=False
        model=self.s.chair_model(self.s.tracks['chair'],narrow,np.zeros_like(self.ids),90)
        self.assertIsNone(model)
        np.testing.assert_array_equal(self.s.mask,old)

    def test_back_only_uses_measured_support_without_renewing_track(self):
        self.chair_view(0)
        for i in range(4):
            full=self.frame(i)[0]
        source=full['anchors']['chair']
        self.chair_view(.58)
        self.depth[395:420,305:334]=780
        self.depth[428:448,307:331]=0
        for i in range(4,13):
            info,mask=self.frame(i)
            anchor=info['anchors']['chair']
            self.assertEqual(anchor['partial'],'back')
            self.assertEqual(anchor['center'],source['center'])
            self.assertEqual(anchor['hits'],source['hits'])
            self.assertLess(anchor['confidence'],source['confidence'])
            self.assertGreater((mask==2).sum(),500)
            self.assertFalse(mask[self.depth[::2,::2]!=1500].any())
        self.assertFalse(self.frame(13)[1].any())
        self.assertNotIn('chair',self.s.tracks)

    def test_back_plane_and_known_floor_are_not_enough_to_start(self):
        self.chair_view(0)
        self.depth[self.depth!=1500]=0
        self.ids[:]=75*(self.depth[::2,::2]>0)
        self.s.floor=np.array([0,.75,0],dtype='f')
        for i in range(5):
            info,mask=self.frame(i)
            self.assertNotIn('chair',info['anchors'])
            self.assertFalse(mask.any())
        self.assertNotIn('chair',self.s.tracks)

    def test_unrelated_or_unconfirmed_back_is_not_a_chair(self):
        self.chair_view(0)
        for i in range(4):
            self.frame(i)
        self.chair_view(.58)
        self.depth[self.depth>0]=1700
        self.assertFalse(self.frame(4)[1].any())
        self.chair_view(.58)
        self.ids[186:212,143:177]=12
        self.assertFalse(self.frame(5)[1].any())
        self.chair_view(.58)
        self.assertFalse(self.frame(6,reset=True)[1].any())
        self.assertFalse(self.frame(7)[1].any())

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

    def cylinder(self, radius=.036, height=.115, gap=0., level=.31, opening=0., slope=0.):
        """Ray-cast an unlabelled white cylinder and its top on the desk."""
        self.desk(level)
        y,x=np.indices(self.depth.shape)
        u=(x-self.K[2])/self.K[0]
        v=(y-self.K[3])/self.K[1]
        # Horizontal cross-section around (x,z)=(.11,1.08).
        a=1+u*u
        b=.11*u+1.08
        d=b*b-a*(.11**2+1.08**2-radius**2)
        side=(b-np.sqrt(np.maximum(d,0)))/a
        top=(level-height-gap+slope*.11)/np.maximum(v+slope*u,1e-6)
        cap=((top*u-.11)**2+(top-1.08)**2<=radius**2)&(v>0)
        hit=cap|((d>=0)&(side*v<=level-gap)&(side*v>=level-height-gap-slope*(side*u-.11)))
        self.depth[hit]=np.rint(1000*np.where(cap,top,side)[hit]).astype('H')
        if opening:
            # No registered depth inside the rim.
            self.depth[cap&((top*u-.11)**2+(top-1.08)**2<opening**2)]=0
        self.rgb[hit]=235
        self.ids[hit[::2,::2]]=0
        return hit[::2,::2]

    def test_white_cup_from_depth_only(self):
        hit=self.cylinder()
        for i in range(3):
            self.assertNotIn('cup',self.frame(i)[0]['anchors'])
        info,mask=self.frame(3)
        cup=info['anchors']['cup']
        np.testing.assert_allclose(cup['center'],[.11,.31,1.08],atol=.02)
        self.assertAlmostEqual(cup['size'][1],.115,delta=.015)
        self.assertGreater(np.count_nonzero((mask==4)&hit),.4*hit.sum())
        self.assertFalse(np.any((mask==4)&~hit))
        # Confirmation does not authorize publishing a stale silhouette.
        self.depth[::2,::2][hit]=0
        info,mask=self.frame(4)
        self.assertNotIn('cup',info['anchors'])
        self.assertFalse((mask==4).any())

    def cluttered_cup(self,height=.11,slope=0.):
        hit=self.cylinder(radius=.047,height=height,level=.5,opening=.035,slope=slope)
        # One connected silhouette at the lower cut, much too wide for a cup.
        y,x=np.indices(self.ids.shape)
        strip=(x>=112)&(x<=181)&(y>=200)&(y<=206)&~hit
        self.depth[::2,::2][strip]=1060
        self.ids[strip]=0
        return hit,strip

    def test_rim_separates_white_cup_from_connected_clutter(self):
        hit,strip=self.cluttered_cup()
        trans=self.eye.copy()
        trans[:3,:3]=cv2.Rodrigues(np.array([.52,-.76,.28],'f'))[0]
        trans[:3,3]=[1.6,-.45,2.]
        other=ObjectTracker(self.K)
        for i in range(5):
            info,mask=self.frame(i)
            shifted,_=other.update(self.rgb,self.depth,trans,self.ids,i)
        center=info['anchors']['cup']['center']
        np.testing.assert_allclose(center,[.11,.5,1.08],atol=.02)
        expected=trans[:3,:3]@center+trans[:3,3]
        np.testing.assert_allclose(shifted['anchors']['cup']['center'],expected,atol=.0001)
        self.assertGreater(np.count_nonzero((mask==4)&hit),.5*hit.sum())
        self.assertFalse(np.any((mask==4)[:,:165]&strip[:,:165]))

    def test_rim_survives_a_split_in_the_measured_desk_labels(self):
        hit,_=self.cluttered_cup()
        self.frame(0)
        self.frame(1)
        # The desk label now splits at a keyboard-sized strip. A smaller
        # patch under the rim still has valid, coplanar desk returns.
        self.ids[:,158:172]=0
        info,mask=self.frame(2)
        self.assertNotIn('cup',info['anchors'])
        self.assertFalse((mask==4).any())
        info,mask=self.frame(3)
        cup=info['anchors']['cup']
        self.assertEqual((cup['first'],cup['hits']),(1,3))
        np.testing.assert_allclose(cup['center'],[.11,.5,1.08],atol=.02)
        self.assertGreater(np.count_nonzero((mask==4)&hit),.5*hit.sum())
        self.assertFalse(np.any((mask==4)&(self.depth[::2,::2]==0)))
        self.assertFalse((mask[:,172:]==1).any())

    def test_new_desk_needs_three_fresh_cup_hits_including_main_patch(self):
        for change in ('rejoin','split','shift','missing'):
            with self.subTest(change=change):
                self.setUp()
                hit,_=self.cluttered_cup()
                labels=self.ids.copy()
                self.ids[:,:165]=0
                for i in range(4):
                    info,_=self.frame(i)
                self.assertIn('cup',info['anchors'])
                # Switch to a disjoint dominant patch, leaving a small
                # measured island at the cup's foot.
                self.ids[:]=labels
                self.ids[:,150:172]=0
                self.ids[:,192:]=0
                if change=='shift':
                    self.eye[0,3]=.045
                elif change=='missing':
                    self.depth[::2,::2][hit]=0
                info,mask=self.frame(4)
                self.assertNotIn('desk',info['anchors'])
                self.assertNotIn('cup',info['anchors'])
                self.assertFalse(mask.any())
                if change in ('shift','missing'):
                    self.assertNotIn('cup',self.s.tracks)
                    continue
                cup=self.s.tracks['cup']
                self.assertEqual((cup['first'],cup['hits']),(4,1))
                if change=='rejoin':
                    self.ids[:]=labels
                info,mask=self.frame(5)
                self.assertIn('desk',info['anchors'])
                self.assertNotIn('cup',info['anchors'])
                self.assertFalse((mask==4).any())
                info,mask=self.frame(6)
                if change=='split':
                    self.assertNotIn('cup',info['anchors'])
                    self.assertFalse((mask==4).any())
                else:
                    cup=info['anchors']['cup']
                    self.assertEqual((cup['first'],cup['hits']),(4,3))
                    self.assertTrue((mask==4).any())

    def test_rim_dip_requires_measured_depth(self):
        hit,_=self.cluttered_cup(height=.1)
        for i in range(4):
            info,_=self.frame(i)
        self.assertIn('cup',info['anchors'])
        self.ids[:,158:172]=0
        # A 48 mm return inside the cup fills the lowest slice. One
        # column of the back rim dips to that level in the higher slices.
        depth=self.depth[::2,::2]
        y,x=np.indices(depth.shape)
        dip=hit&(x==180)&(y<198)
        inside=(depth==0)&(x>=170)&(x<195)&(y>=195)&(y<=205)
        low=inside|dip
        depth[low]=np.rint((.5-.048)*1000*self.K[1]/(2*y[low]-self.K[3])).astype('H')
        info,mask=self.frame(4)
        self.assertIn('cup',info['anchors'])
        self.assertGreater(np.count_nonzero(mask==4),.5*hit.sum())
        self.assertFalse(np.any((mask==4)&~hit))
        depth[dip]=0
        info,mask=self.frame(5)
        self.assertNotIn('cup',info['anchors'])
        self.assertFalse((mask==4).any())

    def test_split_desk_rim_needs_recent_match_current_depth_and_support(self):
        hit,_=self.cluttered_cup()
        for i in range(4):
            info,_=self.frame(i)
        self.assertIn('cup',info['anchors'])
        labels=self.ids.copy()
        self.ids[:,158:]=0
        info,mask=self.frame(4)
        self.assertNotIn('cup',info['anchors'])
        self.assertFalse((mask==4).any())
        self.ids[:,172:]=labels[:,172:]
        depth=self.depth.copy()
        self.depth[::2,::2][hit]=0
        for i in range(5,8):
            info,mask=self.frame(i)
            self.assertNotIn('cup',info['anchors'])
            self.assertFalse((mask==4).any())
        self.depth=depth
        # The short retry window has elapsed. An isolated desk patch
        # alone may neither resume a stale rim nor seed a new cup.
        for i in range(8,13):
            info,mask=self.frame(i,reset=i==9)
            self.assertNotIn('cup',info['anchors'])
            self.assertFalse((mask==4).any())

    def test_split_desk_rejects_a_different_or_closed_rim(self):
        for change in ('shift','taller','closed','no_prior_rim'):
            with self.subTest(change=change):
                self.setUp()
                if change=='no_prior_rim':
                    self.cylinder(level=.5,height=.11,radius=.047)
                else:
                    self.cluttered_cup()
                for i in range(4):
                    info,_=self.frame(i)
                self.assertIn('cup',info['anchors'])
                if change=='shift':
                    self.eye[0,3]=.045  # Inside ordinary cup association range.
                elif change=='closed':
                    self.cylinder(level=.5,height=.11,radius=.047)
                else:
                    self.cluttered_cup(height=.15 if change=='taller' else .11)
                self.ids[:,158:172]=0
                info,mask=self.frame(4)
                self.assertIn('desk',info['anchors'])
                self.assertNotIn('cup',info['anchors'])
                self.assertFalse((mask==4).any())

    def test_lower_section_recovers_a_sloping_rim(self):
        # The low side of this rim falls below the 7 cm section.
        hit,_=self.cluttered_cup(height=.085,slope=.5)
        for i in range(5):
            info,mask=self.frame(i)
        np.testing.assert_allclose(info['anchors']['cup']['center'],[.11,.5,1.08],atol=.02)
        self.assertGreater(np.count_nonzero((mask==4)&hit),.5*hit.sum())
        self.assertFalse(np.any((mask==4)&(self.depth[::2,::2]==0)))

    def add_shelf(self,mode):
        # Extend the upper section around a measured opening. A broad
        # tray and the mug have the same visible wall inside the radius.
        if mode=='separate':
            hit=self.cylinder(radius=.047,height=.11,level=.5,opening=.035)
        else:
            hit,_=self.cluttered_cup()
        y,x=np.indices(self.ids.shape)
        z=.39*self.K[1]/np.maximum(2*y-self.K[3],1.)
        dx=(2*x-self.K[2])*z/self.K[0]-.11
        dz=z-1.08
        shelf=(abs(dx)<.16)&(dz>-.095)&(dz<.125)&~hit
        if mode=='side':
            shelf&=dx<0
        elif mode=='strip':
            shelf&=abs(dz)<.018
        elif mode=='separate':
            # Leave a full pixel gap even where perspective compresses depth.
            shelf&=cv2.dilate(hit.astype('B'),np.ones((3,3),'B'))==0
        self.depth[::2,::2][shelf]=np.rint(1000*z[shelf]).astype('H')
        self.ids[shelf]=0
        return hit

    def test_opening_in_a_broad_tray_is_not_a_cup(self):
        self.add_shelf('tray')
        for i in range(5):
            info,mask=self.frame(i)
            self.assertNotIn('cup',info['anchors'])
            self.assertFalse((mask==4).any())
        self.assertIn('desk',info['anchors'])
        self.assertNotIn('cup',self.s.tracks)

    def test_rim_accepts_one_sided_thin_or_disconnected_clutter(self):
        for mode in ('side','strip','separate'):
            with self.subTest(mode=mode):
                self.setUp()
                hit=self.add_shelf(mode)
                for i in range(5):
                    info,mask=self.frame(i)
                self.assertIn('cup',info['anchors'])
                self.assertGreater(np.count_nonzero(hit&(mask==4)),.4*hit.sum())

    def test_high_bridge_split_requires_recent_confirmation(self):
        signed=np.zeros(self.ids.shape,'f')
        signed[80:112,100:118]=signed[80:112,160:178]=.105
        signed[80:84,118:160]=.17
        def blobs():
            return list(self.s.cup_blobs(signed>0,signed,np.array([0,-1,0],'f')))
        self.assertFalse(blobs())
        self.s.tracks['cup']=dict(hits=3,seen=self.s.tick)
        parts=blobs()
        self.assertEqual(len(parts),2)
        for blob,_,_ in parts:
            self.assertFalse(np.any(blob&(signed>.16)))
        self.s.tick+=5
        self.assertFalse(blobs())

    def test_can_mask_excludes_tall_background_but_preserves_open_rim(self):
        y,x=np.indices(self.ids.shape)
        blob=(x>=140)&(x<158)&(y>=80)&(y<112)
        high=blob&(y<88)
        signed=np.where(high,.156,.105).astype('f')
        self.s.eye=np.zeros(3,'f')
        self.s.xyz=np.stack(((x-149)*.003,.31-signed,np.where(high,1.035,.975)),2).astype('f')
        base=np.array([0,.31,1.],'f')
        up=np.array([0,-1,0],'f')
        for rim in (False,True):
            mask=self.s.cup_mask(base,up,blob,signed,blob,.09,.156,rim)
            np.testing.assert_array_equal(mask,blob if rim else blob&~high)

    def test_unlabelled_cup_needs_local_desk_depth(self):
        self.cylinder()
        _,x=np.indices(self.ids.shape)
        z=self.depth[::2,::2]*.001
        near=(abs((x*2-self.K[2])*z/self.K[0]-.11)<.14)&(abs(z-1.08)<.14)
        self.ids[near]=0
        for i in range(5):
            info,mask=self.frame(i)
            self.assertNotIn('cup',info['anchors'])
            self.assertFalse((mask==4).any())
        self.assertIn('desk',info['anchors'])

    def test_confirmed_cup_does_not_jump_across_a_short_gap(self):
        self.cylinder()
        for i in range(4):
            info,_=self.frame(i)
        self.assertIn('cup',info['anchors'])
        # A different cup on the opposite side needs fresh confirmation.
        self.depth=self.depth[:,::-1].copy()
        self.rgb=self.rgb[:,::-1].copy()
        self.ids=self.ids[:,::-1].copy()
        for i in range(4,10):
            info,mask=self.frame(i)
            self.assertNotIn('cup',info['anchors'])
            self.assertFalse((mask==4).any())
        info,_=self.frame(10)
        self.assertLess(info['anchors']['cup']['center'][0],-.08)

    def test_long_top_rejects_blue_screen_and_unlabelled_carton(self):
        # Both objects have a sloped face above a real table. The blue
        # screen exercises the colour fallback, the carton the shape path.
        for screen in (False,True):
            with self.subTest(screen=screen):
                self.desk(.46)
                y,x=np.indices(self.depth.shape)
                u=(x-self.K[2])/self.K[0]
                v=(y-self.K[3])/self.K[1]
                slope=.67 if screen else .15
                z=(1.05+slope*.46)/(1+slope*v)
                hit=(abs(z*u)<.055)&(z*v>=.295)&(z*v<=.46)
                if screen:
                    self.rgb[hit]=[31,69,180]
                else:
                    top=.295/np.maximum(v,.01)
                    edge=1.05+slope*.165
                    lid=(abs(top*u)<.055)&(top>=edge)&(top<=edge+.03)
                    z[lid]=top[lid]
                    hit|=lid
                self.depth[hit]=np.rint(1000*z[hit]).astype('H')
                self.ids[hit[::2,::2]]=0
                for i in range(5):
                    info,mask=self.frame(i,reset=i==0)
                    self.assertNotIn('cup',info['anchors'])
                    self.assertFalse((mask==4).any())
                self.assertIn('desk',info['anchors'])

    def test_blue_patch_without_a_lower_wall_cannot_start_a_track(self):
        hit=self.cylinder(height=.11)
        self.rgb[hit.repeat(2,axis=0).repeat(2,axis=1)]=[22,42,185]
        y=np.arange(0,self.depth.shape[0],2)[:,None]
        z=self.depth[::2,::2]
        height=.31-(y-self.K[3])*z*.001/self.K[1]
        z[hit&(height<.07)]=0
        for i in range(5):
            info,mask=self.frame(i)
            self.assertNotIn('cup',info['anchors'])
            self.assertFalse((mask==4).any())
        self.assertIn('desk',info['anchors'])

    def test_short_block_on_a_raised_strip_needs_height_above_the_strip(self):
        # Same bare footprint, with and without a low platform. The
        # platform must not count towards the height of the object.
        for height,step,tag,expected in ((.09,.031,0,False),(.09,.031,98,False),
                                         (.09,0.,98,True),(.09,0.,0,True),(.115,.031,0,True)):
            with self.subTest(height=height,step=step,tag=tag):
                self.setUp()
                self.desk(.60)
                y,x=np.indices(self.depth.shape)
                u=(x-self.K[2])/self.K[0]
                v=(y-self.K[3])/self.K[1]
                for rise,width,length in ((step,.19,.05),(height,.03,.015)):
                    if not rise:
                        continue
                    z=(.60-rise)/np.maximum(v,.01)
                    top=(abs(u*z-.11)<width)&(abs(z-1.4)<length)
                    self.depth[top]=np.rint(1000*z[top]).astype('H')
                    self.ids[top[::2,::2]]=tag if rise==height else 0
                front=1.4-.015
                side=(abs(u*front-.11)<.03)&(v*front>=.60-height)&(v*front<=.60-step)
                self.depth[side]=round(1000*front)
                self.ids[side[::2,::2]]=tag
                for i in range(5):
                    info,mask=self.frame(i)
                self.assertIn('desk',info['anchors'])
                self.assertEqual('cup' in info['anchors'],expected)
                self.assertEqual((mask==4).any(),expected)

    def test_sparse_blue_mark_needs_a_wall_or_independent_lid(self):
        # A small mark at the back can shift the axis off the lower wall.
        # Keep a measured flat lid at the geometric centre, and preserve
        # ordinary front labels even when the upper surface is sloped.
        for slope,back,expected in ((.5,True,False),(0.,True,True),(.5,False,True)):
            with self.subTest(slope=slope,back=back):
                self.setUp()
                hit=self.cylinder(height=.135,level=.48,slope=slope)
                self.ids[hit]=98
                depth=self.depth[::2,::2]
                mark=hit&((depth>=1080) if back else (depth<1050))
                self.rgb[mark.repeat(2,0).repeat(2,1)]=[25,46,190]
                for i in range(5):
                    info,mask=self.frame(i)
                self.assertEqual('cup' in info['anchors'],expected)
                if expected:
                    self.assertGreater(np.count_nonzero((mask==4)&hit),.5*hit.sum())
                else:
                    self.assertFalse((mask==4).any())

    def test_screen_majority_cannot_use_blue_alone(self):
        for radius,tag,expected in ((.021,74,False),(.021,0,True),(.036,74,True)):
            with self.subTest(radius=radius,tag=tag):
                self.setUp()
                hit=self.cylinder(radius=radius,height=.105,level=.40)
                self.rgb[hit.repeat(2,0).repeat(2,1)]=[23,55,207]
                self.ids[hit]=tag
                for i in range(5):
                    info,mask=self.frame(i)
                self.assertEqual('cup' in info['anchors'],expected)
                self.assertEqual((mask==4).any(),expected)

    def test_bottle_cap_dropout_does_not_start_a_cup_track(self):
        hit=self.cylinder(height=.105,level=.40)
        y,x=np.indices(self.depth.shape)
        u=(x-self.K[2])/self.K[0]
        v=(y-self.K[3])/self.K[1]
        cap=(abs(1.07*u-.11)<.014)&(v*1.07>=.165)&(v*1.07<.195)
        self.depth[cap]=1070
        self.ids[cap[::2,::2]]=0
        for i in range(5):
            self.frame(i)
        self.depth[cap]=0
        # Seeing the base does not refresh the missing cap.
        for i in range(5,9):
            info,mask=self.frame(i)
            self.assertNotIn('cup',info['anchors'])
            self.assertFalse((mask==4).any())
        self.assertNotIn('cup',self.s.tracks)
        for i in range(9,12):
            info,mask=self.frame(i)
        self.assertEqual(info['anchors']['cup']['first'],9)
        self.assertTrue(((mask==4)&hit).any())

    def test_recent_bottle_does_not_hide_a_neighbouring_cup(self):
        hit=self.cylinder(height=.105,level=.40)
        self.frame(1)
        self.frame(2)
        self.s.tracks['bottle']=dict(seen=self.s.tick,center=np.array([-.02,.40,1.08]))
        for i in range(3,6):
            info,mask=self.frame(i)
        self.assertIn('cup',info['anchors'])
        self.assertTrue(((mask==4)&hit).any())

    def test_bottle_cap_across_missing_neck_requires_same_footprint(self):
        # The bottom return alone looks just like a cup. The neck of a
        # transparent bottle can be missing entirely from the depth map.
        for dx,radius,bottle in ((0.,.014,True),(.062,.014,False),(0.,.003,False)):
            with self.subTest(dx=dx,radius=radius):
                self.depth.fill(0)
                self.ids.fill(0)
                hit=self.cylinder(height=.105,level=.40)
                y,x=np.indices(self.depth.shape)
                u=(x-self.K[2])/self.K[0]
                v=(y-self.K[3])/self.K[1]
                z=.165/np.maximum(v,.01)
                top=(z*u-.11-dx)**2+(z-1.08)**2<=radius**2
                side=(abs(1.07*u-.11-dx)<radius)&(v*1.07>=.165)&(v*1.07<.195)
                cap=top|side
                self.depth[cap]=np.rint(1000*np.where(top[cap],z[cap],1.07)).astype('H')
                self.ids[cap[::2,::2]]=0
                for i in range(5):
                    info,mask=self.frame(i,reset=i==0)
                self.assertIn('desk',info['anchors'])
                self.assertEqual('cup' in info['anchors'],not bottle)
                self.assertEqual(np.any((mask==4)&hit),not bottle)

    def test_depth_only_cup_rejects_other_shapes(self):
        for radius,height,gap in ((.12,.11,0.),(.037,.043,0.),(.035,.26,0.),(.04,.09,.085)):
            with self.subTest(radius=radius,height=height,gap=gap):
                self.s.clear()
                self.depth.fill(0)
                self.cylinder(radius,height,gap)
                for i in range(5):
                    self.assertNotIn('cup',self.frame(i)[0]['anchors'])

    def test_asymmetric_cup_is_invariant_to_world_axes(self):
        self.desk()
        # A partly occluded label is asymmetric in the camera image.
        y,x=np.indices(self.depth.shape)
        patch=(x>350)&(x<378)&(y>311)&(y<348)&((x<360)|(y>332))
        self.depth[patch]=1050
        self.rgb[patch]=[26,44,175]
        self.ids[patch[::2,::2]]=98
        trans=self.eye.copy()
        trans[:3,:3]=cv2.Rodrigues(np.array([.71,-1.03,.36],'f'))[0]
        trans[:3,3]=[2.4,-.72,-1.35]
        other=ObjectTracker(self.K)
        for i in range(5):
            base,_=self.frame(i)
            shifted,_=other.update(self.rgb,self.depth,trans,self.ids,i)
        a,b=base['anchors']['cup'],shifted['anchors']['cup']
        expected=trans[:3,:3]@a['center']+trans[:3,3]
        np.testing.assert_allclose(b['center'],expected,atol=.0001)
        np.testing.assert_allclose(b['size'],a['size'],atol=.0001)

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

    def test_window_separates_bright_regions_joined_by_narrow_glare(self):
        self.window()
        self.rgb[84:382,518:630]=224
        self.rgb[200:206,490:518]=224
        self.ids[42:191,259:315]=8
        self.frame(1)
        info,mask=self.frame(2)
        self.assertIn('window',info['anchors'])
        self.assertFalse(mask[:,270:].any())
        self.assertLess(info['anchors']['window']['size'][0],2.)

    def test_window_needs_measurable_edges_before_tracking(self):
        self.rgb[100:380]=215
        self.rgb[:100]=self.rgb[380:]=40
        self.depth.fill(1800)
        self.ids[50:190]=8
        for i in range(3):
            info,mask=self.frame(i)
            self.assertNotIn('window',info['anchors'])
            self.assertFalse(mask.any())

    def test_dim_measured_pane_is_tracked_when_bright_detector_has_no_pane(self):
        # A night window: the pane is dark and carries measured depth, so the
        # bright-pane detector has nothing to open. The semantic pane label
        # still provides a measured opening with a plane and metric extent.
        self.window()
        self.rgb.fill(40)
        self.depth[84:382,148:490]=2300
        self.frame(1)
        info,mask=self.frame(2)
        self.assertIn('window',info['anchors'])
        self.assertTrue(mask.any())
        self.assertLess(info['anchors']['window']['size'][0],2.)

    def test_dim_pane_follows_a_changed_world_up_and_camera_origin(self):
        self.window()
        self.rgb.fill(40)
        self.depth.fill(2300)
        self.frame(1)
        first=self.frame(2)[0]['anchors']['window']
        # Re-express the same observation after a roll in the pose basis.
        rot=cv2.Rodrigues(np.array([0,0,.21],'f'))[0]
        self.eye[:3,:3]=rot
        self.s.up=-rot[:,1].copy()
        info,mask=self.frame(3)
        moved=info['anchors']['window']
        self.assertEqual((moved['first'],moved['hits']),(1,3))
        np.testing.assert_allclose(moved['up'],self.s.up,atol=.001)
        np.testing.assert_allclose(moved['right'],rot@first['right'],atol=.001)
        self.assertTrue((mask==3).any())
        self.eye[0,3]=.35
        shifted=self.frame(4)[0]['anchors']['window']
        np.testing.assert_allclose(shifted['center'],np.array(moved['center'])+[.35,0,0],atol=.002)

    def test_clipped_window_reuses_only_a_matching_full_pane(self):
        self.window()
        self.frame(1)
        original=self.frame(2)[0]['anchors']['window']
        # The camera moves downward, cropping the top of the same window.
        self.eye[1,3]=.60
        self.rgb.fill(43)
        self.rgb[:272,148:490]=210
        self.depth.fill(2300)
        self.depth[:272,148:490]=0
        self.ids.fill(0)
        self.ids[:136,74:245]=8
        observed=self.frame(3)[0]['anchors']['window']
        for key in ('center','size'):
            np.testing.assert_allclose(observed[key],original[key],atol=.001)
        # Similar appearance on another plane must not revive the anchor.
        self.depth[self.depth!=0]=2550
        self.assertFalse(self.frame(4)[1].any())
        self.assertFalse(self.frame(5,reset=True)[1].any())
        self.assertFalse(self.frame(6)[1].any())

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

    def desk_patches(self, *intervals, near=.85, far=1.5):
        """Separate horizontal supports in camera metres."""
        self.ids.fill(0)
        self.depth.fill(0)
        self.desk()
        z=self.depth*.001
        x=(np.arange(z.shape[1])-self.K[2])*z/self.K[0]
        visible=(z>near)&(z<far)
        visible&=np.logical_or.reduce([(x>lo)&(x<hi) for lo,hi in intervals])
        self.depth[~visible]=0
        self.ids[~visible[::2,::2]]=0

    def test_desk_rectangle_axes_are_invariant_to_world_coordinates(self):
        # A tied minimum rectangle can flip width and depth by 90 degrees
        # when the same points are rounded in two different world frames.
        self.desk_patches((-.25,.25),near=.84,far=1.44)
        for i in range(4):
            original,mask=self.frame(i)
        expected=original['anchors']['desk']
        for seed in (10,13,19):
            with self.subTest(seed=seed):
                pose=np.eye(4)
                rotation=np.random.default_rng(seed).uniform(-1,1,3)
                pose[:3,:3]=cv2.Rodrigues(rotation)[0]
                pose[:3,3]=[2.4,-.72,-1.35]
                other=ObjectTracker(self.K)
                for i in range(4):
                    shifted,actual=other.update(self.rgb,self.depth,pose,self.ids,i)
                desk=shifted['anchors']['desk']
                np.testing.assert_array_equal(actual,mask)
                np.testing.assert_allclose(desk['size'],expected['size'],atol=1e-4)
                for key in ('center','right','up'):
                    target=pose[:3,:3]@expected[key]
                    if key=='center':
                        target+=pose[:3,3]
                    np.testing.assert_allclose(desk[key],target,atol=1e-4)

    def test_disjoint_nearby_desks_require_new_confirmation(self):
        self.desk_patches((-.45,-.05))
        self.frame(1)
        first,_=self.frame(2)
        self.assertLess(first['anchors']['desk']['center'][0],-.2)
        self.assertIsNotNone(self.s.table)
        self.s.tracks['cup']=dict(seen=self.s.tick)
        self.s.tracks['bottle']=dict(seen=self.s.tick)
        self.desk_patches((.05,.45))
        info,mask=self.frame(3)
        self.assertNotIn('desk',info['anchors'])
        self.assertFalse(mask.any())
        self.assertIsNone(self.s.table)
        self.assertNotIn('cup',self.s.tracks)
        self.assertNotIn('bottle',self.s.tracks)
        info,_=self.frame(4)
        desk=info['anchors']['desk']
        self.assertEqual((desk['first'],desk['hits']),(3,2))
        self.assertGreater(desk['center'][0],.2)

    def test_larger_neighbor_does_not_steal_visible_desk(self):
        self.desk_patches((-.46,-.05))
        self.frame(1)
        self.frame(2)
        self.desk_patches((-.40,-.05),(.05,.54))
        info,mask=self.frame(3)
        desk=info['anchors']['desk']
        self.assertEqual((desk['first'],desk['hits']),(1,3))
        self.assertTrue((mask[:,:160]==1).any())
        self.assertFalse((mask[:,160:]==1).any())

    def test_partial_desk_keeps_track_but_publishes_only_measured_pixels(self):
        self.desk_patches((-.53,.53))
        self.frame(1)
        self.frame(2)
        self.desk_patches((.12,.53))
        info,mask=self.frame(3)
        desk=info['anchors']['desk']
        self.assertEqual((desk['first'],desk['hits']),(1,3))
        self.assertFalse((mask[:,:160]==1).any())

    def test_table_front_needs_measured_drop_and_does_not_move_rear(self):
        self.desk_patches((-.4,.4),near=.9,far=1.5)
        # Place a lower surface just beyond the visible front edge.
        self.depth[386:]=1680
        self.frame(1)
        up=np.array([0,-1,0],'f')
        right=np.array([1,0,0],'f')
        center=np.array([0,.31,1.23],'f')
        dims=np.array([.8,.74,.54],'f')
        signed=.31-self.s.xyz[:,:,1]
        support=(self.ids==33)&self.s.valid
        args=support,signed,center,up,center,right,dims
        corrected,axis,size=self.s.near_edge(*args)
        self.assertAlmostEqual(corrected[2]-size[2]/2,.9,delta=.012)
        self.assertAlmostEqual(corrected[2]+size[2]/2,1.5,delta=.002)
        np.testing.assert_allclose(axis,right,atol=.005)
        # An invalid depth band alone must not extend the model.
        self.s.valid[signed<-.085]=False
        self.assertIsNone(self.s.near_edge(*args))

    def test_competing_perpendicular_edge_needs_current_support(self):
        self.s.eye=np.zeros(3,'f')
        self.s.tick=4
        up=np.array([0,-1,0],'f')
        right=np.array([1,0,0],'f')
        center=np.array([0,.31,1.2],'f')
        size=np.array([1.4,.74,.6],'f')
        self.s.table=(center,right,size,3)
        short=(np.array([.38,.31,1.24],'f'),np.array([0,0,1],'f'),
               np.array([.56,.74,.36],'f'))
        line=np.tile([0.,.31,.9],(48,1))
        line[:,0]=np.linspace(-.25,.25,len(line))
        measured=self.s.stabilize_table(short,line,center,up,True)
        np.testing.assert_allclose(measured[1],right)
        # A few points at the intersection cannot confirm the old front.
        self.assertIs(self.s.stabilize_table(short,line[:6],center,up,True),short)
        self.assertIs(self.s.stabilize_table(short,line+[0,0,.2],center,up,True),short)
        self.s.tick=10
        self.assertIs(self.s.stabilize_table(short,line,center,up,True),short)

    def test_clipped_table_span_does_not_snap_or_follow_another_edge(self):
        self.s.tick=2
        up=np.array([0,-1,0],'f')
        right=np.array([1,0,0],'f')
        center=np.array([0,.31,1.2],'f')
        self.s.table=(center,right,np.array([1.6,.74,.6],'f'),1)
        dims=np.array([.5,.74,.6],'f')
        line=np.empty((0,3),'f')
        for x,z in ((.45,0.),(.45,.24),(1.2,0.)):
            observed=(center+[x,0,z],right,dims)
            result=self.s.stabilize_table(observed,line,center,up,False)
            if z or x>1:
                np.testing.assert_allclose(result[0],observed[0])
            else:
                self.assertLess(abs(result[0][0]),.04)
                self.assertGreater(result[2][0],1.5)

    def test_distant_desk_keeps_support_after_resize(self):
        from verify_objects_rt import resized_intrinsics
        y,x=np.indices(self.depth.shape)
        inside=(abs(x-320)<72)&(y>=280)&(y<300)
        z=.31*self.K[1]/(y[inside]-self.K[3])
        self.depth[inside]=np.rint(z*1000).astype('H')
        self.ids[inside[::2,::2]]=33
        self.frame(1)
        native,_=self.frame(2)
        tracker=ObjectTracker(resized_intrinsics(self.K[:4],640,480))
        rgb=cv2.resize(self.rgb,(480,360))
        depth=cv2.resize(self.depth,(480,360),interpolation=cv2.INTER_NEAREST_EXACT)
        ids=cv2.resize(self.ids,(240,180),interpolation=cv2.INTER_NEAREST_EXACT)
        for i in (1,2):
            info,_=tracker.update(rgb,depth,self.eye,ids,i)
        np.testing.assert_allclose(info['anchors']['desk']['center'],
                                   native['anchors']['desk']['center'],atol=.03)

    def test_marginal_floor_cannot_suppress_later_desk(self):
        y=np.indices(self.depth.shape)[0]
        patch=(y>=380)&(y<420)&(abs(np.arange(640)-320)<140)
        self.depth[patch]=np.rint(860*self.K[1]/(y[patch]-self.K[3])).astype('H')
        self.ids[patch[::2,::2]]=3
        info,_=self.frame(1)
        self.assertIsNone(info['floor'])
        self.ids[patch[::2,::2]]=33
        self.frame(2)
        info,_=self.frame(3)
        self.assertIn('desk',info['anchors'])

    def test_pitched_cold_start_needs_broad_measured_floor(self):
        # A steep downward view makes the camera vertical a weak prior.
        y=np.indices(self.depth.shape)[0]
        cosine=.58
        sine=np.sqrt(1-cosine**2)
        denom=cosine*(y-self.K[3])/self.K[1]+sine
        self.ids.fill(3)
        for height,rows in ((.60,480),(1.28,48),(1.28,480)):
            self.depth.fill(0)
            self.depth[:rows]=np.rint(height*1000/denom[:rows]).astype('H')
            info,_=self.frame(1,reset=True)
            if height<.85 or rows<480:
                self.assertIsNone(info['floor'])
            else:
                self.assertIsNotNone(info['floor'])
                np.testing.assert_allclose(info['up'],[0,-cosine,-sine],atol=.002)

        # Large semantics alone cannot establish gravity from two levels.
        self.depth[:240]=np.rint(1800/denom[:240]).astype('H')
        info,_=self.frame(1,reset=True)
        self.assertIsNone(info['floor'])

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

    def test_asymmetric_cup_cluster_is_rigid_equivariant(self):
        points=np.float32([[0,0,0],[.03,.02,0],[.045,.01,.08],[.04,.017,.13],[.07,0,.09]])
        R=cv2.Rodrigues(np.float32([.71,-1.03,.36]))[0]
        t=np.float32([1.4,-.72,.85])
        np.testing.assert_allclose(robust_center(points@R.T+t),R@robust_center(points)+t,atol=2e-6)

    def test_chair_facing_change_must_be_reconfirmed(self):
        self.frame(1)
        def seat(sign):
            return self.s.track('chair',np.float32([0,0,1]),np.float32([sign,0,0]),
                                np.float32([0,-1,0]),[.4,1.,.46],self.ids==0,.8)
        self.assertIsNone(seat(-1))
        self.frame(2)
        self.assertIsNone(seat(1))
        self.frame(3)
        self.assertGreater(seat(1)['right'][0],.99)

    def test_chair_partly_hidden_by_person(self):
        self.ids[40:180,80:190]=75
        self.ids[60:170,145:165]=12
        with patch.object(self.s,'surface',return_value=None) as fit:
            self.assertFalse(self.frame(0)[1].any())
            fit.assert_not_called()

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

    def test_unlabelled_edges_stop_at_foreground(self):
        self.desk()
        self.ids[165:196,120:140]=0
        self.ids[165:196,140:151]=12
        self.frame(1)
        _,m=self.frame(2)
        self.assertTrue(np.all(m[170:190,120:137]==1))
        self.assertFalse(m[170:190,140:151].any())

    def test_sampled_pixels_preserve_raster_order(self):
        from objects_rt import sampled_pixels
        rng=np.random.default_rng(23)
        image=rng.normal(size=(30,44,3)).astype('f')[:,::2]
        for mask in (np.zeros(image.shape[:2],bool),image[:,:,1]>0):
            for stride in (1,4,8,12):
                np.testing.assert_array_equal(sampled_pixels(image,mask,stride),
                                              image[mask][::stride])

    def test_scalar_geometry_percentiles_match_numpy(self):
        from objects_rt import percentile_1d
        rng=np.random.default_rng(37)
        for dtype in ('f','d'):
            for n in (1,2,8,51,101,443):
                values=rng.standard_normal(n).astype(dtype)
                old=values.copy()
                for p in (3,86,90,94):
                    np.testing.assert_allclose(percentile_1d(values,p),np.percentile(values,p),
                                               rtol=1e-6,atol=1e-7)
                np.testing.assert_array_equal(values,old)

    def test_stream_overlaps_geometry_and_tracking_without_mixing_frames(self):
        from stream_room import Stream
        from test_stream_room import RoomStreamTests
        scene=RoomStreamTests._scene()
        labels=np.zeros_like(self.depth,dtype='B')
        scene.predict=lambda rgb,full:(labels,np.full_like(self.ids,rgb[0,0,0]))
        started=threading.Event()
        geometry=threading.Event()
        release=threading.Event()
        published=threading.Event()
        outputs=[]
        def update(rgb,depth,pose,ids,seq,good,reset):
            if seq==1:
                started.set()
                if not release.wait(5):
                    raise TimeoutError('tracker never released')
            return dict(seq=seq,reset=reset),ids
        original=scene.packet
        def build(*args):
            geometry.set()
            return original(*args)
        scene.packet=build
        def write(path,packet):
            end=4+int.from_bytes(packet[:4],'little')
            header=json.loads(packet[4:end])
            outputs.append((header['seq'],header['objects'],packet[-header['objectBytes']:]))
            if len(outputs)==2:
                published.set()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,LS_OBJECTS='1',LS_TRACK_PROCESS='0',LS_EVIDENCE='',LS_STREAM_TIMING='1'), \
                patch('stream_room.Structure',return_value=scene), patch.object(ObjectTracker,'update',staticmethod(update)):
            stream=Stream(Path(tmp),scene.intr,write)
            try:
                self.rgb.fill(1)
                stream.push(self.rgb,self.depth,self.eye,1,0,True,True,False)
                self.assertTrue(started.wait(3))
                self.assertTrue(geometry.wait(3))
                # The one-slot mailbox drops frame 2 while frame 1 is busy.
                # Its reset must still reach the next processed frame.
                for i in (2,3):
                    self.rgb.fill(i)
                    stream.push(self.rgb,self.depth,self.eye,i,i,True,True,i==2)
                    with stream.cv:
                        self.assertTrue(stream.cv.wait_for(
                            lambda:stream.ready is not None and stream.ready[0][3]==i,3))
                self.assertFalse(outputs)
                release.set()
                self.assertTrue(published.wait(4))
            finally:
                release.set()
                stream.close()
            rows=[json.loads(line) for line in (Path(tmp)/'stream.jsonl').read_text().splitlines()]
        self.assertFalse(stream.is_alive())
        self.assertEqual([r['timing']['ready_overwrites'] for r in rows],[0,1])
        self.assertEqual([r['timing']['predicted'] for r in rows],[1,3])
        self.assertEqual([r['timing']['pending_overwrites'] for r in rows],[0,0])
        self.assertEqual(outputs,[(i,dict(seq=i,reset=True),bytes([i])*self.ids.size) for i in (1,3)])

    def test_stream_resets_after_tracker_or_geometry_failure(self):
        for after_planes in (False,True):
            with self.subTest(after_planes=after_planes), patch.dict(
                    os.environ,LS_TRACK_AFTER_PLANES=str(int(after_planes))):
                self.check_stream_failure(after_planes)

    def check_stream_failure(self,after_planes):
        from stream_room import Stream
        from test_stream_room import RoomStreamTests
        scene=RoomStreamTests._scene()
        scene.predict=lambda rgb,full:(np.zeros_like(self.depth,dtype='B'),self.ids)
        failed=threading.Event()
        published=threading.Event()
        resets=[]
        sequences=[]
        original=scene.packet
        def build(*args):
            if args[3]==4:
                raise ValueError('geometry failed before joining the tracker')
            return original(*args)
        scene.packet=build
        def update(rgb,depth,pose,ids,seq,good,reset):
            resets.append(reset)
            if seq==2:
                raise ValueError('bad track')
            return dict(anchors={}),ids
        def write(path,packet):
            end=4+int.from_bytes(packet[:4],'little')
            sequences.append(json.loads(packet[4:end])['seq'])
            published.set()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,LS_OBJECTS='1',LS_TRACK_PROCESS='0',LS_EVIDENCE=''), \
                patch('stream_room.Structure',return_value=scene), patch.object(ObjectTracker,'update',staticmethod(update)), \
                patch('stream_room.traceback.print_exc',side_effect=failed.set):
            stream=Stream(Path(tmp),scene.intr,write)
            try:
                for i in range(1,6):
                    published.clear()
                    failed.clear()
                    stream.push(self.rgb,self.depth,self.eye,i,0,True,True,False)
                    self.assertTrue((failed if i in (2,4) else published).wait(4))
            finally:
                stream.close()
        self.assertEqual(sequences,[1,3,5])
        # Frame 4 fails before the deferred submission point. In either
        # schedule the first successful update afterwards must reset.
        self.assertEqual(resets,[True,False,True,True] if after_planes else [True,False,True,False,True])

    def test_process_tracker_matches_thread_and_closes(self):
        import multiprocessing as mp
        from stream_room import Stream
        from test_stream_room import RoomStreamTests

        self.desk()
        def run(process,late):
            scene=RoomStreamTests._scene()
            scene.predict=lambda rgb,full:(np.zeros(self.depth.shape,'B'),self.ids.copy())
            ready=threading.Event()
            packets=[]
            def publish(path,packet):
                packets.append(packet)
                ready.set()
            with tempfile.TemporaryDirectory() as tmp, patch('stream_room.Structure',return_value=scene), \
                    patch.dict(os.environ,LS_OBJECTS='1',LS_EVIDENCE='',LS_STREAM_TIMING='1',
                               LS_TRACK_PROCESS=str(int(process)),LS_TRACK_AFTER_PLANES=str(int(late))):
                stream=Stream(Path(tmp),scene.intr,publish)
                try:
                    pid=None
                    if process:
                        if stream.worker is None:
                            self.fail('tracker process did not start')
                        pid=stream.worker.process.pid
                        self.assertNotEqual(pid,os.getpid())
                    for i in range(1,7):
                        ready.clear()
                        depth=self.depth if i!=5 else np.zeros_like(self.depth)
                        stream.push(self.rgb,depth,self.eye,i,0,True,True,i==3)
                        self.assertTrue(ready.wait(4))
                finally:
                    stream.close()
                self.assertFalse(stream.is_alive())
                if process:
                    self.assertNotIn(pid,[p.pid for p in mp.active_children()])
                    self.assertIsNone(stream.worker)
                rows=[json.loads(line) for line in (Path(tmp)/'stream.jsonl').read_text().splitlines()]
                self.assertEqual([r['seq'] for r in rows],list(range(1,7)))
                self.assertEqual([bool(r['objects']['anchors']) for r in rows],
                                 [False,True,False,True,False,True])
                self.assertEqual([r['timing'].get('tracking_process') for r in rows],
                                 [True if process else None]*6)
                for row in rows:
                    if process:
                        self.assertEqual(row['timing']['tracking_pid'],pid)
                    else:
                        self.assertNotIn('tracking_pid',row['timing'])
                return packets
        expected=run(False,False)
        for late in (False,True):
            with self.subTest(late=late):
                self.assertEqual(run(True,late),expected)

    def test_process_tracker_disconnect_preserves_generation_order(self):
        import weakref
        from stream_room import Stream
        from test_stream_room import RoomStreamTests

        self.desk()
        scene=RoomStreamTests._scene()
        scene.predict=lambda rgb,full:(np.zeros(self.depth.shape,'B'),self.ids.copy())
        ready=threading.Event()
        packets=[]
        def write(path,packet):
            end=4+int.from_bytes(packet[:4],'little')
            packets.append(json.loads(packet[4:end]))
            ready.set()

        with tempfile.TemporaryDirectory() as tmp, patch('stream_room.Structure',return_value=scene), \
                patch.dict(os.environ,LS_OBJECTS='1',LS_TRACK_PROCESS='1',LS_STREAM_TIMING='1',LS_EVIDENCE=''), \
                patch('stream_room.traceback.print_exc',side_effect=ready.set) as failed:
            stream=Stream(Path(tmp),scene.intr,write)
            try:
                for i in range(1,8):
                    ready.clear()
                    if i==5:
                        # Break the real connection after a reset and two confirmed desks.
                        if stream.worker is None:
                            self.fail('tracker process did not start')
                        slots=[weakref.ref(view) for view in stream.worker.inputs]
                        stream.worker.pipe.close()
                    stream.push(self.rgb,self.depth,self.eye,i,0,True,True,i==3)
                    self.assertTrue(ready.wait(5))
            finally:
                stream.close()
            failed.assert_called_once()
            rows=[json.loads(line) for line in (Path(tmp)/'stream.jsonl').read_text().splitlines()]
        self.assertTrue(all(ref() is None for ref in slots))
        self.assertEqual([p['seq'] for p in packets],[1,2,3,4,6,7])
        self.assertEqual([p['objects'] for p in packets],[r['objects'] for r in rows])
        self.assertEqual([r['timing']['tracking_process'] for r in rows],[True]*4+[False]*2)
        self.assertTrue(all('tracking_pid' not in r['timing'] for r in rows[4:]))
        self.assertEqual([bool(p['objects']['anchors']) for p in packets],
                         [False,True,False,True,False,True])
        generations=[p['objects']['generation'] for p in packets]
        self.assertGreater(generations[4],generations[3])
        self.assertEqual(generations[4],generations[5])

    def test_process_tracker_failure_restarts_on_thread(self):
        from stream_room import Stream
        from test_stream_room import RoomStreamTests

        self.desk()
        for startup in (True,False):
            with self.subTest(startup=startup), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ,LS_OBJECTS='1',LS_EVIDENCE='',LS_STREAM_TIMING='1',LS_TRACK_PROCESS='1'), \
                    patch('stream_room.Structure',return_value=RoomStreamTests._scene()) as scene, \
                    patch('tracking_process.TrackingProcess') as worker, \
                    patch('stream_room.traceback.print_exc') as failed:
                ready=threading.Event()
                failed.side_effect=ready.set
                if startup:
                    worker.side_effect=OSError('spawn failed')
                else:
                    worker.return_value.update.side_effect=EOFError('lost tracker')
                scene.return_value.predict=lambda rgb,full:(np.zeros(self.depth.shape,'B'),self.ids)
                stream=Stream(Path(tmp),scene.return_value.intr,lambda path,packet:ready.set())
                try:
                    for i in range(1 if startup else 0,3):
                        ready.clear()
                        stream.push(self.rgb,self.depth,self.eye,i,0,True,True,False)
                        self.assertTrue(ready.wait(4))
                finally:
                    stream.close()
                failed.assert_called_once()
                if not startup:
                    worker.return_value.close.assert_called_once()
                rows=[json.loads(line) for line in (Path(tmp)/'stream.jsonl').read_text().splitlines()]
                self.assertEqual([r['seq'] for r in rows],[1,2])
                self.assertEqual([bool(r['objects']['anchors']) for r in rows],[False,True])
                self.assertTrue(all(r['timing']['tracking_process'] is False for r in rows))
                self.assertTrue(all('tracking_pid' not in r['timing'] for r in rows))

    def test_stream_packet_uses_current_frame(self):
        from stream_room import Stream
        from test_stream_room import RoomStreamTests
        self.desk()
        pending=threading.Event()
        outputs=[]
        def publish(path,packet):
            n=int.from_bytes(packet[:4],'little')
            header=json.loads(packet[4:4+n])
            outputs.append((header,packet[-header['objectBytes']:]))
            pending.set()
        labels=np.zeros(self.depth.shape,'B')
        scene=RoomStreamTests._scene()
        scene.predict=lambda rgb,full:(labels,self.ids.copy())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,LS_OBJECTS='1',LS_TRACK_PROCESS='0',LS_EVIDENCE=''), \
                patch('stream_room.Structure',return_value=scene):
            stream=Stream(Path(tmp),scene.intr,publish)
            try:
                for i in [1,2,3]:
                    pending.clear()
                    stream.push(self.rgb,self.depth,self.eye,i,0,True,True,i==3)
                    self.assertTrue(pending.wait(4))
            finally:
                stream.close()
        self.assertEqual([h['seq'] for h,m in outputs],[1,2,3])
        self.assertEqual([bool(h['objects']['anchors']) for h,m in outputs],[False,True,False])
        self.assertEqual([any(m) for h,m in outputs],[False,True,False])


if __name__=='__main__':
    unittest.main()
