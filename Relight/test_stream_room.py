"""Sensor-size and foreground regressions. No ONNX model, GPU or dataset required."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from stream_room import Stream, Structure


class RoomStreamTests(unittest.TestCase):
    @staticmethod
    def _scene(h=480,w=640):
        scene=Structure.__new__(Structure)
        scene.intr=[510,510,w/2,h/2,w,h]
        scene.rng=np.random.default_rng(12)
        y,x=np.mgrid[:h:2,:w:2].astype('f')
        scene.ray=np.stack(((x-w/2)/510,(y-h/2)/510,np.ones_like(x)),2)
        scene.reset()
        return scene

    @staticmethod
    def _capture(scene,rgb,depth,labels,seq):
        packet,meta=scene.packet(rgb,depth,np.eye(4,dtype='f'),seq,0,False,True,False,labels)
        offset=4+int.from_bytes(packet[:4],'little')
        raw=np.frombuffer(packet,'B',depth.size*4,offset=offset).reshape(*depth.shape,4)
        return raw[:,:,2]>>5,meta

    def test_depth_holes_use_interior_neighbours_in_horizontal_then_vertical_order(self):
        scene=self._scene()
        z=np.zeros((480,640),'H')
        sampled=z[::2,::2]
        sampled[17,17]=1000
        sampled[17,23]=1053
        sampled[23,20]=1027
        sampled[60,7]=1500
        sampled[60,13]=1555
        sampled[50,3]=sampled[50,-3]=900
        packet,_=scene.packet(np.zeros((*z.shape,3),'B'),z,np.eye(4,dtype='f'),
                              1,0,False,False,True,np.zeros_like(z,'B'))
        start=4+int.from_bytes(packet[:4],'little')
        raw=np.frombuffer(packet,'B',z.size*4,offset=start).reshape(*z.shape,4)
        decoded=raw[::2,::2,0].astype('H')+raw[::2,::2,1].astype('H')*256
        expected=sampled.copy()
        expected[17,20]=expected[20,20]=1026
        np.testing.assert_array_equal(decoded,expected)

    def test_component_growth_excludes_background_and_disconnected_regions(self):
        mask=np.zeros((40,60),bool)
        mask[10,10]=True
        candidates=np.zeros_like(mask)
        candidates[10,13:30]=True
        candidates[11:14,30]=True  # Diagonally connected.
        candidates[10,34:54]=True
        expected=mask.copy()
        expected[:,:31]|=candidates[:,:31]
        Structure.extend_connected(mask,candidates,mask)
        np.testing.assert_array_equal(mask,expected)
        previous=mask.copy()
        Structure.extend_connected(mask,~candidates,np.zeros_like(mask))
        np.testing.assert_array_equal(mask,previous)

    def test_packed_depth_material_and_softness_match_byte_layout(self):
        rng=np.random.default_rng(68)
        shape=(32,48)
        z=rng.integers(0,6000,shape,dtype='H')
        clean=rng.integers(0,5,shape,dtype='B')
        alpha=rng.integers(0,256,shape,dtype='B')
        broad=rng.integers(0,256,shape,dtype='B')
        softness=rng.uniform(0,64,shape).astype('f')
        cable=rng.random(shape)<.1
        for floor_id in (-1,2):
            raw=Structure.pack_map(z,clean,alpha,softness,cable,floor_id,broad)
            expected=clean*32+np.where(clean>0,alpha>>3,np.minimum(softness*.84,31)).astype('B')
            if floor_id>0:
                expected[cable]=160+floor_id
            self.assertEqual(raw.dtype,np.uint8)
            np.testing.assert_array_equal(raw[:,:,:2],z.view('B').reshape(*shape,2))
            np.testing.assert_array_equal(raw[:,:,2],expected)
            np.testing.assert_array_equal(raw[:,:,3],broad)

    def test_semantic_wall_bit_rides_in_object_label_byte(self):
        scene=self._scene()
        depth=np.zeros((480,640),'H')
        rgb=np.full((480,640,3),121,'B')
        labels=np.zeros((480,640),'B')
        labels[100:300,100:500]=1  # semantic wall
        labels[300:400,100:500]=2  # semantic floor
        mask=np.zeros((240,320),'B')
        mask[60:70,60:70]=3         # an object label inside the wall region
        objects={'generation':1,'anchors':{},'up':None,'floor':None}
        packet,meta=scene.packet(rgb,depth,np.eye(4,dtype='f'),1,0,False,True,False,
                                 labels,(objects,mask))
        extra=meta['objectBytes']
        self.assertEqual(extra,mask.size)
        got=np.frombuffer(packet,'B',extra,offset=len(packet)-extra).reshape(240,320)
        wall=labels[::2,::2]==1
        np.testing.assert_array_equal((got&128)!=0,wall)
        np.testing.assert_array_equal(got&127,mask)

    def test_writer_timing_is_opt_in_and_does_not_change_packets(self):
        depth=np.zeros((480,640),'H')
        rgb=np.full((480,640,3),121,'B')
        labels=np.zeros_like(depth,'B')
        def run(objects,timed,late=False):
            scene=self._scene()
            scene.predict=lambda im,full=False:(labels,labels[::2,::2]) if full else labels
            packets=[]
            def write(path,data):
                packets.append(data)
            # Deterministic writer clock in ms, including a 5 ms join only
            # when a tracker was submitted. No clock calls in normal mode.
            ticks=[10,11,13,16,20,25,31,38,46,55]+([60,62] if objects else [57])
            if not timed:
                ticks=[]
            with tempfile.TemporaryDirectory() as tmp, patch('stream_room.Structure',return_value=scene), \
                    patch.dict(os.environ,LS_OBJECTS=str(int(objects)),LS_STREAM_TIMING=str(int(timed)),
                               LS_TRACK_AFTER_PLANES=str(int(late)),LS_TRACK_PROCESS='0' if objects else '1',
                               LS_EVIDENCE=''), \
                    patch('stream_room.time.perf_counter_ns',side_effect=[n*1000000 for n in ticks]) as clock:
                stream=Stream(Path(tmp),scene.intr,write)
                try:
                    # Hold the mailbox lock so the first frame cannot be consumed.
                    with stream.cv:
                        for i in (1,2):
                            stream.push(rgb,depth,np.eye(4),i,0,True,True,i==1)
                finally:
                    stream.close()
                self.assertFalse(stream.is_alive())
                self.assertEqual(clock.call_count,len(ticks))
                self.assertEqual(len(packets),1)
                row=json.loads((Path(tmp)/'stream.jsonl').read_text())
                self.assertEqual(row['seq'],2)
                return packets[0],row

        for objects in (False,True):
            with self.subTest(objects=objects):
                plain,baseline=run(objects,False)
                packet,row=run(objects,True)
                later,delayed=run(objects,True,late=True)
                self.assertEqual(packet,plain)
                self.assertEqual(later,plain)
                self.assertEqual(delayed['timing'].pop('tracking_after_planes',False),objects)
                self.assertEqual(delayed['timing'],row['timing'])
                self.assertNotIn('timing',baseline)
                self.assertEqual(row.pop('timing'),dict(
                    pushed=2,predicted=1,pending_overwrites=1,ready_overwrites=0,
                    geometry_parts_ms=dict(submit=1,prepare=2,planes=3,surfaces=4,edges=5,
                                           sensor=6,opacity=7,map=8,jpeg=9),
                    geometry_ms=45,wait_tracking_ms=5 if objects else 0,
                    pack_write_ms=2,writer_ms=52 if objects else 47))
                for item in (row,baseline):
                    item.pop('ms')
                self.assertEqual(row,baseline)

    def test_wall_material_identity(self):
        scene=Structure.__new__(Structure)
        scene.reset()
        a=np.array([0.,0.,-1.,3.25])
        scene.wall_material(a)
        np.testing.assert_equal(scene.wall_material(np.array([0.,.06,-.998,3.34])),a)
        parallel=np.array([0.,0.,-1.,3.65])
        np.testing.assert_equal(scene.wall_material(parallel),parallel)

    def test_tilted_floor_keeps_texture_frame(self):
        x,z=np.mgrid[-1:1:.05,1:3:.05].astype('f')
        p=np.stack((x,1.42-.05*z,z),2).reshape(-1,3)
        anchor=np.array([0,-1,0,1.4],'f')
        clutter=p[::8]+[0,-.6,0]
        live,basis=Structure.refine_floor(np.vstack((p,clutter)).astype('f'),anchor)
        self.assertLess(abs(p@live[:3]+live[3]).max(),.002)
        np.testing.assert_array_equal(basis,[0,-1,0,np.float32(1.4)])
        self.assertIsNone(Structure.refine_floor(clutter,anchor))

    def test_wall_at_both_sensor_sizes(self):
        for height in (400,480):
            with self.subTest(height=height):
                w=640
                scene=self._scene(height,w)
                depth=np.full((height,w),2200,'H')
                depth[80:250,260:350]=900
                rgb=np.full((height,w,3),172,'B')
                # A varnished inset is coplanar, with individual desaturated
                # pixels. It must not acquire brick texture through the holes.
                rgb[100:240,50:180]=[184,165,150]
                rgb[110:220:5,60:170:5]=170
                # Model a semantic mistake. Depth alone must veto the foreground.
                labels=np.ones_like(depth,dtype='B')
                for seq,tracked in enumerate((True,True,False)):
                    packet,metadata=scene.packet(rgb,depth,np.eye(4,dtype='f'),seq,
                                                 0,False,tracked,seq==0,labels)
                    end=4+int.from_bytes(packet[:4],'little')
                    self.assertEqual(json.loads(packet[4:end])['seq'],seq)
                    raw=np.frombuffer(packet,'B',height*w*4,offset=end).reshape(height,w,4)
                    mask=raw[:,:,2]>>5
                    self.assertFalse(mask[90:240,270:340].any())
                    self.assertFalse(mask[120:220,70:160].any())
                    self.assertEqual(packet[end+height*w*4:][:2],b'\xff\xd8')
                    if tracked:
                        self.assertGreater(metadata['coverage'],.8)
                    else:
                        self.assertFalse(mask.any())

    def test_wall_history_expires_before_vote_and_matches_basis(self):
        h,w=480,640
        scene=self._scene()
        depth=np.full((h,w),2200,'H')
        rgb=np.full((h,w,3),172,'B')
        labels=np.ones_like(depth,dtype='B')
        scene.packet(rgb,depth,np.eye(4,dtype='f'),0,0,False,True,True,labels)
        self.assertEqual(len(scene.history),1)
        self.assertIsInstance(scene.history[0][1],tuple)
        # An expired entry (age >= 7) must be pruned before voting on seq 10.
        scene.history=[(0,scene.history[0][1],scene.history[0][2])]
        scene.packet(rgb,depth,np.eye(4,dtype='f'),10,0,False,True,False,labels)
        self.assertTrue(all(seq>=4 for seq,_,_ in scene.history))

    def test_bright_white_wall_bridges_connected_zero_depth(self):
        h,w=480,640
        scene=self._scene()
        depth=np.full((h,w),2200,'H')
        # Wide IR-glare z==0 band (>48 px wide) directly touching measured wall.
        depth[80:360,320:560]=0
        rgb=np.full((h,w,3),249,'B')
        labels=np.ones_like(depth,dtype='B')
        packet,metadata=scene.packet(rgb,depth,np.eye(4,dtype='f'),0,0,False,True,True,labels)
        end=4+int.from_bytes(packet[:4],'little')
        raw=np.frombuffer(packet,'B',h*w*4,offset=end).reshape(h,w,4)
        mask=raw[:,:,2]>>5
        self.assertTrue(mask[200,500]>0)
        self.assertGreater(metadata['coverage'],.85)

    def test_dim_lintel_above_wood_trim(self):
        h,w=480,640
        scene=self._scene()
        rgb=np.full((h,w,3),[114,98,90],'B')
        rgb[164:]=[88,46,12]
        depth=np.full((h,w),2550,'H')
        labels=np.full_like(depth,6,dtype='B')
        labels[100:164]=1
        labels[164:]=4
        ids,_=self._capture(scene,rgb,depth,labels,1)
        self.assertGreater((ids[100:164]>0).mean(),.65)
        self.assertFalse(ids[164:].any())

    def test_pale_door_strip_cannot_validate_disconnected_cabinet(self):
        rgb=np.full((480,640,3),40,'B')
        depth=np.full((480,640),2400,'H')
        labels=np.full_like(depth,6,dtype='B')
        # A glossy panel loses saturation along one side. The narrow pale
        # strip is otherwise large enough to promote the small inset at left.
        rgb[:240,340:430]=[191,174,168]
        rgb[:300,430:]=[185,162,143]
        rgb[40:120,50:110]=[212,208,238]
        labels[:240,340:]=1
        labels[40:120,50:110]=1
        ids,_=self._capture(self._scene(),rgb,depth,labels,1)
        self.assertFalse(ids[:,340:].any())
        self.assertFalse(ids[40:120,50:110].any())

    def test_sparse_warm_speckles_do_not_turn_a_wall_into_a_door(self):
        rgb=np.full((480,640,3),[164,153,150],'B')
        # Morphological closing links the speckles across an otherwise
        # neutral wall. Only actual colour measurements can veto the wall.
        rgb[::12,::12]=[248,177,139]
        depth=np.full((480,640),2400,'H')
        labels=np.ones_like(depth,dtype='B')
        ids,_=self._capture(self._scene(),rgb,depth,labels,1)
        self.assertGreater((ids>0).mean(),.95)

    def test_trusted_white_wall_above_monitor_needs_real_depth(self):
        rgb=np.full((480,640,3),[202,191,201],'B')
        depth=np.full((480,640),2400,'H')
        scene=self._scene()
        labels=np.ones_like(depth,dtype='B')
        self._capture(scene,rgb,depth,labels,1)
        labels[:]=6
        labels[120:176,310:430]=1
        labels[120:176,310:350]=0  # neutral extension, same measured depth
        rgb[176:,310:430]=32
        depth[176:,310:430]=1300
        ids,_=self._capture(scene,rgb,depth,labels,12)
        self.assertTrue(ids[132:160,320:420].all())
        self.assertFalse(ids[178:,310:430].any())
        depth[120:176,351:430]=0
        ids,_=self._capture(scene,rgb,depth,labels,24)
        self.assertFalse(ids.any())

    def test_wide_wall_refits_slope_without_moving_material_or_covering_foreground(self):
        scene=self._scene()
        rgb=np.full((480,640,3),[131,124,121],'B')
        labels=np.ones((480,640),'B')
        depth=np.full((480,640),2100,'H')
        _,first=self._capture(scene,rgb,depth,labels,1)
        # A small normal error leaves a large depth residual across the view.
        ray_x=(np.arange(640)-320)/510.
        depth[:]=np.rint(2100/(1.+.095*ray_x)).astype('H')
        depth[80:225,455:540]=1600
        ids,second=self._capture(scene,rgb,depth,labels,2)
        self.assertEqual(first['basis'],second['basis'])
        self.assertTrue(ids[75:400,595:625].all())
        self.assertTrue(ids[75:400,15:45].all())
        self.assertFalse(ids[90:212,468:525].any())

    def test_print_and_cables_do_not_veto_empty_wall_inside_their_box(self):
        h,w=480,640
        rgb=np.full((h,w,3),211,'B')
        depth=np.full((h,w),2550,'H')
        labels=np.ones_like(depth,dtype='B')
        labels[72:230,32:156]=5
        # Text-like strokes form an L. Its bounding box contains bare wall.
        for y in range(72,350,12):
            rgb[y:y+2,40:200]=45
            if y<148:rgb[y:y+2,190:515]=45
        ids,_=self._capture(self._scene(),rgb,depth,labels,1)
        self.assertFalse(ids[85:215,55:134].any())
        self.assertFalse(ids[90:130,240:456].any())
        self.assertGreater((ids[205:308,270:467]>0).mean(),.95)

    def test_small_wall_patch_needs_established_plane_and_fresh_depth(self):
        scene=self._scene()
        rgb=np.full((480,640,3),190,'B')
        depth=np.full((480,640),2400,'H')
        labels=np.full_like(depth,6,dtype='B')
        labels[100:196,300:400]=1
        ids,_=self._capture(scene,rgb,depth,labels,1)
        self.assertFalse(ids.any())
        self._capture(scene,rgb,depth,np.ones_like(labels),2)
        depth[100:196,330:400]=0
        ids,_=self._capture(scene,rgb,depth,labels,12)
        self.assertFalse(ids.any())
        depth[:]=2400
        ids,_=self._capture(scene,rgb,depth,labels,22)
        self.assertTrue(ids[114:180,312:390].all())

    def test_split_trusted_wall_keeps_adjacent_piece_only(self):
        scene=self._scene()
        rgb=np.full((480,640,3),190,'B')
        depth=np.full((480,640),2400,'H')
        self._capture(scene,rgb,depth,np.ones_like(depth,dtype='B'),1)
        labels=np.full_like(depth,6,dtype='B')
        labels[100:220,200:290]=1
        labels[100:180,298:350]=1   # same wall beyond a thin window strip
        labels[100:180,500:552]=1   # same size, not connected
        labels[100:220,290:298]=4
        ids,_=self._capture(scene,rgb,depth,labels,12)
        self.assertTrue(ids[112:208,212:278].all())
        self.assertTrue(ids[112:168,306:340].all())
        self.assertFalse(ids[:,480:].any())

    def test_parallel_wall_bands_leave_a_slot_for_a_crossing_wall(self):
        h,w=480,640
        scene=self._scene()
        rgb=np.full((h,w,3),142,'B')
        labels=np.ones((h,w),'B')
        u=np.arange(w,dtype='f')
        side=np.rint(500*510/np.maximum(u-320,1)).astype('H')
        for seq,level in ((1,2600),(2,2380)):
            self._capture(scene,rgb,np.full((h,w),level,'H'),labels,seq)
        depth=np.full((h,w),2600,'H')
        depth[:,480:]=side[480:]
        self._capture(scene,rgb,depth,labels,3)
        depth[:240,:480]=2380
        ids,meta=self._capture(scene,rgb,depth,labels,20)
        self.assertEqual(len(meta['planes']),3)
        self.assertTrue(ids[60:420,510:630].all())
        self.assertTrue(ids[20:220,40:460].all())
        self.assertTrue(ids[260:460,40:460].all())

    def test_parallel_wall_bands_keep_distinct_materials_across_a_pan(self):
        h,w=480,640
        scene=self._scene()
        rgb=np.full((h,w,3),142,'B')
        depth=np.full((h,w),2600,'H')
        labels=np.ones_like(depth,dtype='B')

        self._capture(scene,rgb,depth,labels,1)
        # A new, parallel foreground panel must not become a second wall.
        depth[:110]=2380
        ids,_=self._capture(scene,rgb,depth,labels,2)
        self.assertFalse(ids[30:80,400:560].any())
        # After observing each wall on its own, both are valid in one view.
        depth[:]=2380
        self._capture(scene,rgb,depth,labels,3)
        depth[110:]=2600
        labels[110:230]=4
        depth[35:95,240:320]=850
        for seq,split in ((4,230),(5,390)):
            labels[:split]=1
            labels[split-120:split]=4
            depth[:split-120]=2380
            depth[35:95,240:320]=850
            ids,meta=self._capture(scene,rgb,depth,labels,seq)
            self.assertEqual(len(meta['planes']),2)
            self.assertFalse(ids[45:85,250:310].any())
            self.assertFalse(ids[split-110:split-10].any())
            for row,level in ((60,2.38),(430,2.60)):
                index=int(ids[row,450])
                self.assertGreater(index,0)
                self.assertAlmostEqual(meta['basis'][index-1][3],level,places=3)


if __name__=='__main__':
    unittest.main()
