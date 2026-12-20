"""Sensor-size and foreground regressions. No ONNX model, GPU or dataset required."""
import json
import unittest

import numpy as np
from stream_room import Structure


class RoomStreamTests(unittest.TestCase):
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
                scene=Structure.__new__(Structure)
                scene.intr=[510,510,w/2,height/2,w,height]
                scene.rng=np.random.default_rng(12)
                y,x=np.mgrid[:height:2,:w:2].astype('f')
                scene.ray=np.stack(((x-w/2)/510,(y-height/2)/510,np.ones_like(x)),2)
                scene.reset()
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


if __name__=='__main__':
    unittest.main()
