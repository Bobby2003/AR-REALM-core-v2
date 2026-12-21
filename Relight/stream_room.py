"""Causal structural tracking and synchronized browser packets. No scene assets."""
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
import sys, json, time, threading, struct, traceback, os
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'RealityEdit'))


class Structure:
    def __init__(self, intr):
        import onnxruntime as ort
        import torch
        self.torch = torch
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        providers = ['CPUExecutionProvider']
        if torch.cuda.is_available() and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.insert(0, ('CUDAExecutionProvider', {'do_copy_in_default_stream':True}))
        self.net = ort.InferenceSession(str(ROOT/'RealityEdit/indoor_ade512.onnx'), options, providers=providers)
        self.gpu = self.net.get_providers()[0].startswith('CUDA')
        print('Stream semantics', self.net.get_providers(),flush=True)
        self.lut = np.zeros(150,np.uint8)
        self.lut[[0,3,5,8,100,22,27]] = [1,2,3,4,5,6,6]
        self.intr = intr
        fx,fy,cx,cy,w,h = intr
        y,x = np.mgrid[:h,:w].astype('f')
        self.ray = np.stack(((x-cx)/fx,(y-cy)/fy,np.ones_like(y)),2)[::2,::2].copy()
        self.rng = np.random.default_rng(18)
        self.reset()

    def reset(self):
        self.planes = []
        self.down = np.array([0,1,0],dtype='f')
        self.window = None
        self.levels={}
        self.previous=None
        self.sheets=[]
        self.history=[]
        self.reflectance={}
        self.wall_materials=[]
        self.floor_luma=[]
        self.horizontal={}
        self.trusted_walls={}
        self.env = np.full((6,3),.37,'f')

    def predict(self,rgb,*,full=False):
        torch = self.torch
        x = cv2.resize(rgb,(512,512)).astype('f')
        x -= np.float32([123.675,116.28,103.53])
        x /= np.float32([58.395,57.12,57.375])
        x = np.ascontiguousarray(x.transpose(2,0,1)[None])
        if self.gpu:
            output = torch.empty((1,150,128,128),device='cuda')
            io = self.net.io_binding()
            io.bind_cpu_input(self.net.get_inputs()[0].name,x)
            io.bind_output(self.net.get_outputs()[0].name,'cuda',0,np.float32,tuple(output.shape),output.data_ptr())
            self.net.run_with_iobinding(io)
            io.synchronize_outputs()
            logits = torch.nn.functional.interpolate(output,(240,320),mode='bilinear',align_corners=False)
            scores,ids=logits.max(1)
            if full:
                raw_ids=ids[0].byte()
            weak=(ids==0)&(scores-logits.logsumexp(1)<-.49)
            # A credible poster hypothesis vetoes wall paint even when wall ranks first.
            sheet=(ids==0)&(scores-logits[:,100]<2.6)
            ids=ids.masked_fill(sheet,100)
            weak &= ~sheet
            ids=ids.masked_fill(weak,149)[0].byte().cpu().numpy()
            if full:
                raw_ids=raw_ids.cpu().numpy()
        else:
            logits = self.net.run(None,{'pixel_values':x})[0][0]
            ids = logits.argmax(0)
            raw_ids=ids
        labels=cv2.resize(self.lut[ids],rgb.shape[1::-1],interpolation=cv2.INTER_NEAREST)
        if full:
            return labels,cv2.resize(raw_ids.astype('B',copy=False),(rgb.shape[1]//2,rgb.shape[0]//2),
                                     interpolation=cv2.INTER_NEAREST)
        return labels

    def wall_material(self,anchor):
        # Plane fits can alternate as a wall enters at a grazing angle. Keep
        # texture phase and diffuse estimates independent of the winning fit.
        for prior in self.wall_materials:
            if prior[:3]@anchor[:3]>.99 and abs(prior[3]-anchor[3])<.15:
                return prior
        self.wall_materials.append(anchor.copy())
        self.wall_materials=self.wall_materials[-24:]
        return anchor

    @staticmethod
    def refine_plane(pts,anchor):
        # Fit geometry to current observations while keeping the texture frame
        # fixed. A strip under a desk cannot reliably constrain both slopes.
        error=pts@anchor[:3]+anchor[3]
        close=abs(error)<.19
        if close.sum()<24:return None
        live=anchor.copy()
        live[3]-=np.median(error[close])
        for tolerance in (.135,.065,.04):
            patch=pts[abs(pts@live[:3]+live[3])<tolerance]
            if len(patch)<60:break
            center=patch.mean(0)
            _,s,v=np.linalg.svd(patch-center,full_matrices=False)
            if s[1]<.085*np.sqrt(len(patch)):break
            n=v[-1]
            if n@anchor[:3]<0:n=-n
            if n@anchor[:3]<.993:break
            candidate=np.r_[n,-np.median(patch@n)].astype('f')
            if abs(candidate[3]-anchor[3])>.22:break
            residual=abs(pts@candidate[:3]+candidate[3])
            if (residual<.05).sum()<.94*(abs(pts@live[:3]+live[3])<.05).sum():break
            live=candidate
        return live,anchor

    # Keep the original entry point for floor-only callers.
    refine_floor=refine_plane

    @staticmethod
    def refine_wall(pts,eq):
        # A trusted normal can drift far enough to lose one side of a broad
        # wall. Refit only if we gain substantial support without trading away
        # the already aligned region. Never loosen the foreground threshold.
        if len(pts)<300:return eq
        residual=abs(pts@eq[:3]+eq[3])
        aligned=residual<.04
        count=aligned.sum()
        if count<80 or np.count_nonzero((residual>=.04)&(residual<.16))<.25*count:
            return eq
        fit=Structure.refine_plane(pts,eq)
        if fit is None:return eq
        current=fit[0]
        error=abs(pts@current[:3]+current[3])
        if (error<.04).sum()<1.25*count or np.count_nonzero(aligned&(error>.06))>.03*count:
            return eq
        return current

    def fit(self,p,k,eye):
        # Sample only semantic support. Reject narrow strips and non-structural normals.
        if len(p)<45: return None
        # Match previously confirmed walls before proposing new ones. A weak
        # peripheral plane must not evict an observed wall after a rapid pan.
        if k==1 and self.trusted_walls:
            known=np.asarray(list(self.trusted_walls.values()),dtype='f')
            errors=abs(np.einsum('ij,kj->ik',known[:,:3],p)+known[:,3,None])
            visible=(known[:,:3]@eye+known[:,3])>.25
            votes=(errors<.075).sum(1)*visible
            j=votes.argmax()
            if votes[j]>max(82,.17*len(p)):
                eq=known[j]
                points=p[errors[j]<.075]
                live=eq.copy()
                live[3]=-np.median(points@eq[:3])
                return live,eq
        if len(p)>850: p=p[self.rng.integers(len(p),size=850)]
        a,b,c = p[self.rng.integers(len(p),size=(3,48))]
        n = np.cross(b-a,c-a)
        n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-6)
        scores = (abs(np.einsum('ij,kj->ik',n,p)-np.sum(n*a,1)[:,None])<.045).sum(1)
        scores[np.linalg.norm(n,axis=1)<.99]=0
        j = scores.argmax()
        if scores[j]<max(35,len(p)*.19): return None
        sub = p[abs((p-a[j])@n[j])<.045]
        mid = sub.mean(0)
        _,s,v = np.linalg.svd(sub-mid,full_matrices=False)
        if s[1]<.045*np.sqrt(len(sub)): return None
        normal = v[-1]
        if normal@(eye-mid)<0: normal=-normal
        vertical = normal@self.down
        if k==1 and (abs(vertical)>.30 or len(sub)<155): return None
        if k!=1:
            down = normal if k==3 else -normal
            if down@self.down<.76 or abs(normal@(eye-mid))<.55: return None
            if not self.levels and abs(normal@(eye-mid))>=.8:self.down=down
            if down@self.down<.976:return None
            self.down=self.down*.97+down*.03
            self.down/=np.linalg.norm(self.down)
            level=float(self.down@mid)
            if k in self.levels and abs(level-self.levels[k])>.26:return None
            if k not in self.levels and abs(normal@(eye-mid))<.8:return None
            self.levels[k]=.92*self.levels.get(k,level)+.08*level
            # A room shares one floor/ceiling coordinate system. Average
            # observations before locking the grain direction and phase.
            if k not in self.horizontal:
                self.horizontal[k]=[self.down.copy(),level,1]
            direction,height,count=self.horizontal[k]
            if count<65:
                a=1./(count+1)
                direction=(1-a)*direction+a*down
                direction/=np.linalg.norm(direction)
                height=height*(1-a)+float(mid@direction)*a
                self.horizontal[k]=[direction,height,count+1]
            stable=np.r_[direction,-height].astype('f')*(1 if k==3 else -1)
            if count==1:self.planes.append((k,stable))
            return np.r_[normal,-normal@mid].astype('f'),stable
        d = -normal@mid
        candidates=[old for t,old in self.planes if t==k and old[:3]@normal>.968
                    and abs(old[:3]@mid+old[3])<.18]
        if candidates:
            old=min(candidates,key=lambda o:abs(o[:3]@mid+o[3]))
            return np.r_[normal,d].astype('f'),old
        eq=np.r_[normal,d].astype('f')
        self.planes.append((k,eq))
        self.planes=self.planes[-24:]
        return eq,eq

    @staticmethod
    def extend_connected(mask,candidates,support):
        # Component labels are dense. Index only candidate pixels and
        # mark their whole component if it touches measured support.
        if not candidates.any() or not support.any():
            return
        count,labels=cv2.connectedComponents(candidates.astype('B'))
        touch=cv2.dilate(support.astype('B'),np.ones((7,7),'B'))
        linked=np.zeros(count,bool)
        linked[labels[(touch!=0)&candidates]]=True
        if linked.any():
            pixels=np.flatnonzero(candidates)
            mask.flat[pixels]|=linked[np.take(labels,pixels)]

    @staticmethod
    def pack_map(z,clean,alpha,softness,cable,floor_id,broad):
        # Keep the fallback softness in bytes and interleave the four
        # channels once. A nonzero material selects the packed ID/alpha.
        material=np.minimum(softness*.84,31).astype('B')
        cv2.copyTo(clean*32+(alpha>>3),clean,material)
        if floor_id>0:
            material[cable]=160+floor_id
        return cv2.merge((z.view('B').reshape(*z.shape,2),material,broad))

    def packet(self,rgb,depth,T,seq,stamp,replay,good,reset,lab,object_data=None,timing=None):
        if timing is not None:
            timing['submit_ns']=time.perf_counter_ns()
        if reset: self.reset()
        # Plane candidates use the segmentation grid. Restore sensor resolution
        # before foreground tests, thin silhouettes, lighting and publication.
        source,original_depth=rgb,depth
        rgb=cv2.resize(rgb,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
        depth=depth[::2,::2]
        lab=lab[::2,::2].copy()
        # Semantic wall coverage for room material replacement (dense, even
        # across IR-washed depth holes and wall-plane refit gaps). The extra
        # high bit in the object-label byte is independent of the object ids.
        semantic_wall=(lab==1)
        eye = T[:3,3]
        R = T[:3,:3]
        motion=0.
        if self.previous is not None:
            motion=float(np.linalg.norm(R[:,2]-self.previous[:,2])*self.intr[0])
        self.previous=R.copy()
        ys,xs = np.s_[::3,::3]
        rays = self.ray[ys,xs]@R.T
        colors = rgb[ys,xs].astype('f')/255.
        # The six axes are signed coordinate selectors. Gather RGB samples
        # by flat index to preserve raster order without repeated mask scans.
        for j in range(6):
            m=rays[:,:,j]>.69 if j<3 else rays[:,:,j-3]<-.69
            indices=np.flatnonzero(m)
            if len(indices)>90:
                samples_rgb=np.take(colors.reshape(-1,3),indices,axis=0)
                self.env[j]=.92*self.env[j]+.08*np.clip((samples_rgb**2.2).mean(0),.1,.85)
        win=lab[ys,xs]==4
        if good and np.count_nonzero(win)>80:
            win&=colors.mean(2)>.63
            if np.count_nonzero(win)>80:
                direction=rays[win].mean(0)
                distances=[-(eq[:3]@eye+eq[3])/(eq[:3]@direction)
                           for k,eq in self.planes if k==1 and eq[:3]@direction<-.63]
                hit=[t for t in distances if .65<t<5.]
                dist=float(np.median(hit)) if hit else 3.
                pos=eye+direction*(dist-.08)
                self.window=pos if self.window is None else self.window*.978+pos*.022
        # Fill only small interior gaps with consistent measured depths on opposing sides.
        z=depth.copy()
        valid=(z>220)&(z<6000)
        z[~valid]=0
        # Use interior views, horizontally first so the vertical pass can
        # reuse newly filled pixels. The validated sum fits in uint16.
        for a,mid,b in ((z[:,:-6],z[:,3:-3],z[:,6:]),(z[:-6],z[3:-3],z[6:])):
            if not mid.size:
                continue
            fill=(mid==0)&(a>0)&(b>0)&(cv2.absdiff(a,b)<55)
            cv2.copyTo((a+b)>>1,fill.view('B'),mid)
        p=eye+rays*(z[ys,xs,None]*.001).astype('f')
        ids=np.zeros_like(lab)
        planes=[]
        basis=[]
        red,green,blue=cv2.split(rgb)
        low=cv2.min(cv2.min(red,green),blue)
        high=cv2.max(cv2.max(red,green),blue)
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        broad=cv2.blur(gray,(17,17))
        softness=np.minimum(cv2.distanceTransform(valid.astype('B'),cv2.DIST_L2,3),32)*2
        # Protect printed matter even when only the centre of a sheet is recognised.
        protected=(lab==5).astype('B')
        for contour in cv2.findContours(protected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(contour)>225:
                box=cv2.minAreaRect(contour)
                cv2.fillConvexPoly(protected,cv2.boxPoints(box).astype('i'),1)
        # Keep recent sheet positions in world coordinates while the camera pans.
        fx,fy,cx,cy,w,h=[x*.5 for x in self.intr]
        observed=[]
        for contour in cv2.findContours(protected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,ww,hh=cv2.boundingRect(contour)
            if ww*hh<950: continue
            patch=z[y:y+hh:4,x:x+ww:4]
            measured=patch[patch>0]
            if measured.size<40:continue
            corners=cv2.boxPoints(cv2.minAreaRect(contour))
            rays2=np.column_stack(((corners-[cx,cy])/[fx,fy],np.ones(4)))
            observed.append((seq,eye+(rays2@R.T)*np.median(measured)*.001))
        self.sheets=[s for s in self.sheets if seq-s[0]<16]
        for _,corners in self.sheets:
            cam=(corners-eye)@R
            if cam[:,2].min()<.3:continue
            pixels=cam[:,:2]/cam[:,2:]*[fx,fy]+[cx,cy]
            cv2.fillConvexPoly(protected,pixels.astype('i'),1)
        self.sheets.extend(observed)
        protected=cv2.dilate(protected,np.ones((11,11),'B'))
        trim=(low<54)|(high>253)|((high-low)>44)|(protected>0)
        # A hard per-pixel chroma cut fragments varnished panels into pale
        # "wall" islands. Reject connected warm wood neighbourhoods when the
        # surrounding finish has both a red-green and green-blue gradient.
        honey=(cv2.subtract(red,green)>6)&(cv2.subtract(green,blue)>5)
        warmth=cv2.subtract(red,blue)
        # A wide filter alone spreads the colour of a dark wooden frame
        # onto a dim neutral lintel. Require local evidence of varnish too.
        warm_panel=((cv2.blur(honey.astype('f'),(31,31))>.59)&
                    (cv2.blur(warmth,(31,31))>27)&(cv2.blur(warmth,(9,9))>26))
        panel=cv2.morphologyEx(warm_panel.astype('B'),cv2.MORPH_CLOSE,np.ones((13,13),'B'))
        trim|=cv2.dilate(panel,np.ones((9,9),'B'))>0
        # White sheets on wood missed by the semantic model have repeated dark strokes.
        strokes=(cv2.subtract(broad,gray)>14).astype('f')
        printed=(cv2.blur(strokes,(23,13))>.064)&(broad>164)&(gray>140)
        rows=cv2.morphologyEx(printed.astype('B'),cv2.MORPH_OPEN,np.ones((5,11),'B'))
        if cv2.countNonZero(rows)>138:
            # Strokes can join a poster to leaves, cables and the desk. Only
            # expand the veto near an observed or reprojected sheet; do not
            # discard every wall pixel inside the component's bounding box.
            margin=cv2.dilate(protected,np.ones((29,21),'B'))|cv2.dilate(rows,np.ones((5,5),'B'))
            for contour in cv2.findContours(cv2.dilate(rows,np.ones((29,15),'B')),
                                            cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                x,y,w,h=cv2.boundingRect(contour)
                if h>65 and w>36 and rows[y:y+h,x:x+w].mean()>.14 and protected[y:y+h,x:x+w].any():
                    patch=np.s_[max(y-12,0):y+h+12,max(x-8,0):x+w+8]
                    trim[patch]|=margin[patch]>0
        lab[(lab==1)&trim]=0
        # A locked horizontal plane remains usable under furniture even when
        # the classifier sees only a small patch. Require measured support.
        floor=None
        if good and 2 in self.horizontal and self.horizontal[2][2]>14:
            normal,height,_=self.horizontal[2]
            floor=np.r_[-normal,height].astype('f')
            dist=cv2.transform(self.ray,(normal@R)[None])*(z*np.float32(.001))+(normal@eye-height)
            floor_like=(abs(dist)<.065)&(z>0)&(red>blue)&(gray>9)&(gray<132)
            floor_like&=(lab==0)|(lab==2)
            lab[floor_like]=2
        if timing is not None:
            timing['prepare_ns']=time.perf_counter_ns()
        hits={}
        for k in (2,3,1):
            if not good: break
            mask=(lab[ys,xs]==k)&(z[ys,xs]>0)
            samples=np.take(p.reshape(-1,3),np.flatnonzero(mask),axis=0)
            pts=samples
            fits=[]
            parallel=False
            for _ in range(3 if k==1 else 1):
                # A parallel band must not use up the slot of a crossing wall.
                # The browser accepts four planes in total.
                if len(fits)==2 and not parallel or len(planes)+len(fits)>=4:break
                if k==2 and floor is not None and len(pts)>25:
                    fit=self.refine_plane(pts,floor)
                    if fit is None:break
                else:
                    fit=self.fit(pts,k,eye)
                if fit is None:
                    if k==1:break
                    if len(pts)<20: break
                    known=[o for t,o in self.planes if t==k]
                    if not known: break
                    votes=[int(np.sum(abs(pts@o[:3]+o[3])<.068)) for o in known]
                    if max(votes)<max(20,.45*len(pts)):break
                    o=known[int(np.argmax(votes))]
                    fit=(o,o)
                eq,anchor=fit
                if fits and abs(eq[:3]@fits[0][0][:3])>.94:
                    if len(fits)>1:break
                    # A lintel and a recessed wall can face the same way. Only
                    # admit both after each has independently earned trust.
                    first=tuple(fits[0][1])
                    second=tuple(anchor)
                    if (first==second or first not in self.trusted_walls
                            or second not in self.trusted_walls or eq[:3]@fits[0][0][:3]<.99):
                        break
                    parallel=True
                fits.append((eq,anchor))
                if k==1:
                    pts=pts[abs(pts@eq[:3]+eq[3])>.10]
            for index,(eq,anchor) in enumerate(fits):
                if k==1 and len(fits)==1 and tuple(anchor) in self.trusted_walls:
                    eq=self.refine_wall(samples,eq)
                basis.append((self.wall_material(anchor) if k==1 else anchor).tolist())
                planes.append([k,*eq.tolist()])
                den=cv2.transform(self.ray,(eq[:3]@R)[None])
                hit=-(eq[:3]@eye+eq[3])/np.minimum(den,-.09)
                hits[len(planes)]=hit
                region=(lab==k)&(ids==0)&(den<-.09)&(hit>.25)&(hit<5.5)
                err=abs(den*(z*np.float32(.001)-hit))
                support=region&(z>0)&(err<(.039+.009*hit*hit))
                if k==1:
                    support &= abs(den)>.36
                    wall_neutral=((lab==0)&~trim&(ids==0)&(den<-.36)&(hit>.25)&(hit<5.5)
                                  &(err<(.042+.006*hit*hit))&(gray>80)&(z>0))
                    if parallel and index==0:
                        # The broad far-depth tolerance can overlap both walls.
                        # Reserve samples better explained by the second fit.
                        other=fits[1][0]
                        slope=cv2.transform(self.ray,(other[:3]@R)[None])
                        residual=abs(slope*(z*np.float32(.001))+(other[:3]@eye+other[3]))
                        closer=(err<=residual)|(slope>=-.36)
                        support &= closer
                        wall_neutral &= closer
                    # Grow onto adjoining neutral wall paint with the same measured depth.
                    halo=cv2.dilate(support.astype('B'),np.ones((17,17),'B'))
                    support|=(halo>0)&wall_neutral
                    cand_neutral=wall_neutral&((high-low)<28)
                    self.extend_connected(support,cand_neutral,support)
                if k==2:
                    # Recover dim floor beneath desks where semantic logits favour furniture.
                    halo=cv2.dilate(support.astype('B'),np.ones((47,47),'B'))
                    support|=(halo>0)&(lab==0)&(ids==0)&(err<.029)&(gray>24)&(gray<100)&(z>0)
                    warm=(red>green)&(red>blue)&(gray>13)&(gray<98)
                    support|=(halo>0)&warm&(ids==0)&(err<.052)&(z>0)
                radius=24
                spread=cv2.dilate(support.astype('B'),np.ones((2*radius+1,)*2,'B'))
                extend=region&(z==0)&(spread>0)
                if k==1:
                    # Bridge wider IR-washed z==0 holes on bright neutral white walls
                    # when directly connected to measured support on the same plane.
                    cand=region&(z==0)&((high-low)<28)&(gray>110)
                    self.extend_connected(extend,cand,support)
                if k==2:
                    extend&=((gray>36)|warm)&(cv2.absdiff(broad,gray)<17)
                z[extend]=(hit[extend]*1000).astype('H')
                ids[support|extend]=len(planes)
        if timing is not None:
            timing['planes_ns']=time.perf_counter_ns()
        # Optional scheduling experiment: let the two CPU-heavy stages
        # finish before starting the tracker for this same capture.
        if callable(object_data):
            object_data=object_data()
        # Keep foreground silhouettes, dark trim, highlights and saturated objects intact.
        near = cv2.erode(np.where(z>0,z,65535).astype(np.uint16),np.ones((3,3),np.uint8))
        ids[(z.astype('i')-near>85)|(lab==4)]=0
        clean=np.zeros_like(ids)
        self.history=[s for s in self.history if seq-s[0]<7]
        # Bright glare can make a varnished partition look neutral. Use its
        # connected warm neighbourhood once per frame for all wall candidates.
        wood=None
        for i in range(1,len(planes)+1):
            kind=planes[i-1][0]
            plane_key=tuple(basis[i-1]) if kind==1 else kind
            width=5 if kind==1 else 3
            part=cv2.morphologyEx((ids==i).astype('B'),cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(width,width)))
            _,cc,stats,_=cv2.connectedComponentsWithStats(part)
            # Reproject previously accepted surface points to vote for ambiguous patches.
            votes=np.zeros(len(stats),'i')
            for old_seq,old_key,points in self.history:
                if old_key!=plane_key:continue
                q=(points-eye)@R
                uv=(q[:,:2]*[fx,fy]/np.maximum(q[:,2:],.1)+[cx,cy]).astype('i')
                x,y=uv.T
                good_uv=(x>=0)&(x<gray.shape[1])&(y>=0)&(y<gray.shape[0])&(q[:,2]>.2)
                x,y=x[good_uv],y[good_uv]
                match=abs(z[y,x]*.001-q[good_uv,2])<.09
                votes+=np.bincount(cc[y[match],x[match]],minlength=len(stats)).astype('i')
            area=stats[:,4]
            minimum=2750 if kind==1 else 250
            keep=(area>minimum)|((area>minimum*.28)&(votes>12))
            if kind==1:
                # A previously established wall can shrink behind foliage or
                # a monitor. Require fresh semantic AND measured support when
                # the recent voting window is empty. Never promote hole fills.
                if plane_key in self.trusted_walls:
                    observed=np.bincount(cc[valid&(lab==1)],minlength=len(stats))
                    keep|=(area>.70*minimum)&(observed>.80*area)
                    # A monitor can leave only a small, well measured patch
                    # of white paint. Do not relax the test for depth holes.
                    pale=(valid&(low>135)&(high-low<30)&(warmth<14)
                          &(abs(hits[i]-depth*np.float32(.001))<.065))
                    paint=np.bincount(cc[pale],minlength=len(stats))
                    keep|=(area>.50*minimum)&(observed>.40*area)&(paint>.75*area)
                # Reject surviving islands along the boundary of a wood panel.
                adjacent=cv2.dilate(panel,np.ones((27,27),'B'))
                overlap=np.bincount(cc[adjacent>0],minlength=len(stats))
                eligible=overlap<.50*area
                # A narrow strip cut by the image edge cannot establish wall
                # continuity next to a poster or an occluding cabinet.
                edge=(stats[:,0]==0)|(stats[:,0]+stats[:,2]>=gray.shape[1]-2)
                eligible[edge&(stats[:,2]<gray.shape[1]*.21)&(stats[:,3]>stats[:,2])]=False
                if wood is None:
                    # Closing groups the observations, but its synthetic fill
                    # must not turn sparse warm highlights into votes for wood.
                    warm=(gray>150)&(warmth>18)
                    joined=cv2.morphologyEx(warm.astype('B'),cv2.MORPH_CLOSE,np.ones((15,15),'B'))
                    _,labels,sizes,_=cv2.connectedComponentsWithStats(joined)
                    large=sizes[:,4]>=1500
                    large[0]=False
                    wood=warm&large[labels]
                covered=np.bincount(cc[wood],minlength=len(stats))
                eligible&=~((covered>.30*area)&(covered>1500))
                eligible[0]=False
                # Rejected wood must not validate a smaller disconnected patch.
                if np.any(eligible&(area>minimum)):
                    keep|=area>750
                elif np.any(keep&eligible):
                    # A sliver claimed by another plane can split one wall.
                    # Admit pieces that touch an accepted part of the same fit.
                    accepted=cv2.dilate((keep&eligible)[cc].astype('B'),np.ones((15,15),'B'))>0
                    keep|=(area>750)&(np.bincount(cc[accepted],minlength=len(stats))>0)
                keep&=eligible
            keep[0]=False
            if kind==1 and area[keep].sum()>4500:
                self.trusted_walls[tuple(basis[i-1])]=np.asarray(basis[i-1],dtype='f')
                if len(self.trusted_walls)>16:self.trusted_walls.pop(next(iter(self.trusted_walls)))
            clean[keep[cc]]=i
        # A fitted wall and ceiling meet along a straight projected line. Resolve
        # their overlap by nearest intersection, without painting foreground objects.
        for ci,ceiling in enumerate(planes,1):
            if ceiling[0]!=3:continue
            for wi,wall in enumerate(planes,1):
                if wall[0]!=1:continue
                band=(19,19)
                join=(cv2.dilate((clean==wi).astype('B'),np.ones(band,'B'))&
                      cv2.dilate((clean==ci).astype('B'),np.ones(band,'B')))>0
                meet=np.minimum(hits[ci],hits[wi])
                join&=(gray>74)&(high-low<42)&(abs(z*np.float32(.001)-meet)<.17)
                clean[join]=np.where(hits[ci][join]<hits[wi][join],ci,wi)
        reflectance=[]
        for i,plane in enumerate(planes,1):
            observed=(clean[ys,xs]==i)&valid[ys,xs]
            history_pts=p[observed]
            key=tuple(basis[i-1]) if plane[0]==1 else plane[0]
            if len(history_pts):self.history.append((seq,key,history_pts[::3]))
            if len(history_pts)>35:
                # Robust running diffuse prior under changing camera exposure.
                ref=np.median(colors[observed],axis=0)**2.2
                ref=np.clip(ref/(.55+.78*np.sqrt(ref.mean())),.035,.84)
                if plane[0]==2 and len(history_pts)>180:
                    # A moving camera observes both sunlit and shadowed parts.
                    # Keep a shared robust floor prior across local plane refits.
                    self.floor_luma.append(ref)
                    self.floor_luma=self.floor_luma[-240:]
                    ref=np.quantile(self.floor_luma,.70,axis=0).astype('f')
                prior=self.reflectance.get(key,ref)
                gain=.018 if plane[0]==1 else .06
                self.reflectance[key]=prior+gain*np.clip(ref-prior,-.18,.18)
            reflectance.append(self.reflectance.get(key,np.full(3,.34)).tolist())
        if timing is not None:
            timing['surfaces_ns']=time.perf_counter_ns()
        broad=cv2.blur(gray,(9,9))
        # Preserve thin, high-contrast silhouettes within the plane, e.g. cables.
        detail=cv2.absdiff(gray,broad)
        ridge=cv2.subtract(cv2.morphologyEx(gray,cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))),gray)
        floor_id=next((i for i,t in enumerate(planes,1) if t[0]==2),-1)
        thin=((ridge>15)|((high-low<28)&(high>135)&(detail>10))|
              (cv2.subtract(blue,red)>9)|((gray<22)&(detail>6)))&((lab==2)|(clean==floor_id))
        thin=cv2.medianBlur(thin.astype('B'),3)
        thin=cv2.morphologyEx(thin,cv2.MORPH_CLOSE,np.ones((3,3),'B'))
        _,cc,stats,_=cv2.connectedComponentsWithStats(thin)
        preserve=(stats[:,4]>31)|(np.max(stats[:,2:4],axis=1)>13)
        preserve[0]=False
        thin=preserve[cc].astype('B')
        cable=(thin>0)&(clean==floor_id)&(cv2.subtract(broad,gray)>9)&(broad>58)
        cable|=(cv2.dilate(cable.astype('B'),np.ones((3,3),'B'))>0)&(thin>0)&(clean==floor_id)&(gray<cv2.add(broad,10))
        clean[((thin>0)&~cable)|((clean==floor_id)&(gray<10))]=0
        for i,plane in enumerate(planes,1):
            if plane[0]==1:
                gaps=cv2.morphologyEx((clean==i).astype('B'),cv2.MORPH_CLOSE,np.ones((9,9),'B'))
                clean[(gaps>0)&(clean==0)&~trim&(gray>96)&(detail<12)&
                      (abs(hits[i]-z*np.float32(.001))<.11)]=i
                # Bridge narrow holes only if the same wall is visible on both
                # sides, colour agrees and there is no nearer depth sample.
                sides=(clean==i).astype('f')
                count=cv2.boxFilter(sides,-1,(51,5),normalize=False)
                mean=cv2.boxFilter(sides*gray,-1,(51,5),normalize=False)/np.maximum(1,count)
                enclosed=cv2.morphologyEx(sides,cv2.MORPH_CLOSE,np.ones((1,29),'B'),
                                          borderType=cv2.BORDER_CONSTANT,borderValue=0)
                consistent=(abs(hits[i]-z*np.float32(.001))<.14)|(z==0)
                bridge=(clean==0)&(enclosed>0)&(count>38)&(abs(gray-mean)<23)&(detail<13)&consistent
                bridge&=(gray>94)&(high-low<40)&(lab!=4)&(lab!=5)
                z[bridge]=(hits[i][bridge]*1000).astype('H')
                clean[bridge]=i
                # Fine negative ridges inside otherwise flat walls are often cables.
                wires=(ridge>16)&(clean==i)
                wirereg=cv2.morphologyEx(wires.astype('B'),cv2.MORPH_CLOSE,np.ones((5,5),'B'))
                _,link,lines,_=cv2.connectedComponentsWithStats(wirereg)
                active=(lines[:,4]>10)&(np.max(lines[:,2:4],axis=1)>11)
                active[0]=False
                clean[active[link]&wires]=0
            if plane[0]!=2:continue
            gaps=cv2.morphologyEx((clean==i).astype('B'),cv2.MORPH_CLOSE,np.ones((7,7),'B'))
            clean[(gaps>0)&(thin==0)&(clean==0)&(lab==2)&(gray>13)&
                  (abs(hits[i]-z*np.float32(.001))<.08)]=i
            # A neighbourhood test avoids puncturing dark floors at individual
            # noisy samples. Do not cross wires, foreground edges or invalid gaps.
            votes=cv2.blur((clean==i).astype('f'),(7,7))
            near_plane=abs(hits[i]-z*np.float32(.001))<.075
            clean[(votes>.38)&(clean==0)&near_plane&(thin==0)&(detail<10)&(broad>11)]=i
            # Dark floor pixels with real depth should be contiguous, but a
            # single bright or invalid sample must not pull the mat across a leg.
            fill=(lab==2)&near_plane&(clean==0)&(votes>.18)&(broad>12)&(broad<58)&(thin==0)
            clean[fill]=i
        # Remove isolated classification pinholes while retaining long silhouettes.
        small=cv2.medianBlur(clean,5)
        repair=(clean==0)&(small!=0)&(thin==0)&(detail<10)&(gray>39)&(protected==0)
        clean[repair]=small[repair]
        if floor_id>0:
            dark=(broad<68)&(detail<9)&(thin==0)&(clean==0)
            stable=cv2.medianBlur((clean==floor_id).astype('B'),7)
            clean[dark&(stable>0)&(abs(hits[floor_id]-z*np.float32(.001))<.11)]=floor_id
        # Edge-aware opacity is packed below the structural ID in the same byte.
        if floor_id>0:
            cable&=abs(hits[floor_id]-z*np.float32(.001))<.055
        if timing is not None:
            timing['edges_ns']=time.perf_counter_ns()
        rgb,depth=source,original_depth
        shape=depth.shape[::-1]
        def up(a):return cv2.resize(a,shape,interpolation=cv2.INTER_NEAREST)
        valid=(depth>220)&(depth<6000)
        z=np.where(valid,depth,up(z))
        clean=up(clean)
        softness=cv2.resize(softness,shape)
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        broad=cv2.blur(gray,(17,17))
        cable=up(cable.astype('B')).astype(bool)
        # Re-check depth and colour at sensor resolution, including boundaries
        # crossing the coarser segmentation grid.
        if floor_id>0:
            hit=cv2.resize(hits[floor_id],shape)
            front=valid&(z<hit*1000-90)
            # Bright neutral hardware is foreground. Warm highlights on the
            # same plane around a dark cable should keep the wood material.
            bright=(gray>137)&(cv2.subtract(gray,broad)>10)&(
                (cv2.subtract(rgb[:,:,0],rgb[:,:,2])<24)|(gray>218))
            clean[(clean==floor_id)&(front|bright)]=0
            cable&=~front&(gray<cv2.add(broad,10))
        clean[(clean!=0)&(cv2.subtract(broad,gray)>36)]=0
        if timing is not None:
            timing['sensor_ns']=time.perf_counter_ns()
        mask=(clean>0).astype('B')*255
        if hasattr(getattr(cv2,'ximgproc',None),'guidedFilter'):
            alpha=cv2.ximgproc.guidedFilter(gray,mask,6,72)
        else:
            def avg(x): return cv2.blur(x,(7,7))
            g=cv2.resize(gray,None,fx=.5,fy=.5).astype('f')
            m=cv2.resize(mask,None,fx=.5,fy=.5).astype('f')
            mean=avg(g)
            mean_mask=avg(m)
            a=(avg(g*m)-mean*mean_mask)/(avg(g*g)-mean*mean+72)
            alpha=cv2.resize(np.clip(avg(a)*g+avg(mean_mask-a*mean),0,255).astype('B'),gray.shape[::-1])
        alpha=cv2.blur(alpha,(3,3))
        # Low-signal silhouettes need a wider transition than well exposed edges.
        cv2.copyTo(cv2.blur(mask,(13,13)),(broad<54).view('B'),alpha)
        clean[alpha<64]=0
        if timing is not None:
            timing['opacity_ns']=time.perf_counter_ns()
        raw=self.pack_map(z,clean,alpha,softness,cable,floor_id,broad)
        if timing is not None:
            timing['map_ns']=time.perf_counter_ns()
        ok,jpg=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[1,94])
        if not ok: raise RuntimeError('JPEG')
        head=dict(seq=seq,stamp=stamp,replay=replay,good=bool(good),reset=bool(reset),intr=self.intr,T=T.tolist(),
                  planes=planes,basis=basis,reflectance=reflectance,down=self.down.tolist(),env=self.env.tolist(),motion=motion,
                  light=self.window.tolist() if self.window is not None else [-2,-1,3],
                  coverage=round(float(np.mean(clean>0)),5),filled=int(((z>0)&~valid).sum()))
        # The timing record belongs to the writer, never to the RGB-D header.
        if timing is not None:
            timing['geometry_ns']=time.perf_counter_ns()
        extra=b''
        if object_data is not None:
            # Geometry and tracking read the same immutable capture. Join
            # before serializing so overlays never lag behind the RGB-D data.
            if isinstance(object_data, Future):
                object_data=object_data.result()
                if timing is not None:
                    timing['joined_ns']=time.perf_counter_ns()
            head['objects'],mask=object_data
            if mask.shape==semantic_wall.shape and semantic_wall.any():
                labeled=mask.copy()
                labeled[semantic_wall]|=128
                extra=labeled.tobytes()
            else:
                extra=mask.tobytes()
            head['objectBytes']=len(extra)
        header=json.dumps(head,allow_nan=object_data is None).encode()
        return b''.join((struct.pack('<I',len(header)),header,raw,jpg,extra)),head


class Stream(threading.Thread):
    def __init__(self,out,intr,write):
        super().__init__(daemon=True)
        self.scene=Structure(intr)
        self.objects=None
        if os.getenv('LS_OBJECTS')=='1':
            from objects_rt import ObjectTracker
            self.objects=ObjectTracker(intr)
        self.after_planes=self.objects is not None and os.getenv('LS_TRACK_AFTER_PLANES')=='1'
        self.process_requested=self.objects is not None and os.getenv('LS_TRACK_PROCESS')=='1'
        self.worker=None
        if self.process_requested:
            try:
                from tracking_process import TrackingProcess
                self.worker=TrackingProcess(intr)
            except Exception:
                traceback.print_exc()
                print('Object tracker startup failed, using thread',flush=True)
        self.out,self.write=out,write
        self.pending=None
        self.cv=threading.Condition()
        self.end=False
        self.epoch=0
        self.ready=None
        self.finished=False
        # Update and snapshot both one-slot mailbox counters under self.cv.
        self.counts=None
        if os.getenv('LS_STREAM_TIMING')=='1':
            self.counts=dict(pushed=0,predicted=0,pending_overwrites=0,ready_overwrites=0)
        self.predictor=threading.Thread(target=self.infer,daemon=True)
        self.predictor.start()
        self.start()

    def push(self,rgb,depth,T,seq,stamp,replay,good,reset):
        with self.cv:
            self.epoch+=int(reset)
            if self.counts is not None:
                self.counts['pushed']+=1
                self.counts['pending_overwrites']+=int(self.pending is not None)
            self.pending=(rgb.copy(),depth.copy(),T.astype('f'),seq,stamp,replay,good,self.epoch)
            self.cv.notify_all()

    def close(self):
        with self.cv:
            self.end=True
            self.cv.notify_all()
        self.predictor.join(10)
        self.join(10)

    def infer(self):
        # Two bounded mailboxes. Geometry can run while the GPU segments a newer
        # frame, but labels never cross frame IDs and no frame waits in a FIFO.
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda:self.pending or self.end)
                    if not self.pending:return
                    item,self.pending=self.pending,None
                labels=self.scene.predict(item[0],full=True) if self.objects else self.scene.predict(item[0])
                with self.cv:
                    if self.counts is not None:
                        self.counts['predicted']+=1
                        self.counts['ready_overwrites']+=int(self.ready is not None)
                    self.ready=(item,labels)
                    self.cv.notify_all()
        finally:
            with self.cv:
                self.finished=True
                self.cv.notify_all()

    def run(self):
        try:
            self.write_frames()
        finally:
            if self.worker is not None:
                self.worker.close()
                self.worker=None  # Release the shared input slot even if the stream is retained.

    def write_frames(self):
        epoch=-1
        extra=None

        def submit_tracking():
            # Called synchronously by the writer. Keep the submitted future
            # for the failure path even if packet construction raises.
            nonlocal extra
            assert self.objects is not None
            rgb,depth,T,seq,_,_,good,generation=item
            target=self.worker or self.objects
            extra=tracker.submit(target.update,rgb,depth,T,ids,seq,good,generation!=epoch)
            return extra

        # The executor starts its one worker only when objects are enabled.
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='objects') as tracker, \
                (self.out/'stream.jsonl').open('w') as log:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda:self.ready or self.finished)
                    if not self.ready:return
                    (item,labels),self.ready=self.ready,None
                    timing=self.counts.copy() if self.counts is not None else None
                try:
                    extra=job=None
                    if timing is not None:
                        start=time.perf_counter_ns()
                    if self.objects:
                        labels,ids=labels
                        job=submit_tracking if self.after_planes else submit_tracking()
                    packet,head=self.scene.packet(*item[:-1],item[-1]!=epoch,labels,job,timing)
                    epoch=item[-1]
                    if self.worker is not None and self.objects is not None:
                        # A local fallback must start a newer generation.
                        # Copy the counter only, never the remote anchors.
                        self.objects.generation=head['objects']['generation']
                    self.write(self.out/'current.rgbd',packet)
                    if timing is not None:
                        end=time.perf_counter_ns()
                    head['ms']=round(time.time()*1000-head['stamp'],2)
                    if os.getenv('LS_EVIDENCE') and (item[3]//100 != getattr(self,'last',-1) or item[3]%100 in (1,2,3)):
                        self.last=item[3]//100
                        self.write(self.out/('sample%d.rgbd'%item[3]),packet)
                        print('stream capture',item[3],flush=True)
                    row={k:head[k] for k in ('seq','stamp','coverage','filled','ms','good')}
                    if timing is not None:
                        if self.process_requested:
                            timing['tracking_process']=self.worker is not None
                            if self.worker is not None and (pid:=self.worker.process.pid) is not None:
                                timing['tracking_pid']=pid
                        if self.after_planes:
                            timing['tracking_after_planes']=True
                        geometry=timing.pop('geometry_ns')
                        joined=timing.pop('joined_ns',geometry)
                        # Compute deltas after publication, outside every measured stage.
                        stages={}
                        previous=start
                        for name in ('submit','prepare','planes','surfaces','edges','sensor','opacity','map'):
                            mark=timing.pop(name+'_ns')
                            stages[name]=round((mark-previous)/1e6,3)
                            previous=mark
                        stages['jpeg']=round((geometry-previous)/1e6,3)
                        row['timing']=dict(
                            timing,geometry_parts_ms=stages,geometry_ms=round((geometry-start)/1e6,3),
                            wait_tracking_ms=round((joined-geometry)/1e6,3),
                            pack_write_ms=round((end-joined)/1e6,3),
                            writer_ms=round((end-start)/1e6,3))
                    if self.objects:
                        row.update(objects=head['objects'],intr=head['intr'],T=head['T'])
                    print(json.dumps(row),file=log,flush=True)
                except Exception:
                    # A geometry failure can precede the normal join. Drain
                    # this update before resetting and accepting a new frame.
                    if extra is not None:
                        wait([extra])
                        if self.worker is not None and (error:=extra.exception()) is not None:
                            # The failed future can retain the shared slot and
                            # pipe buffers via the worker's traceback.
                            if error.__traceback__ is not None:
                                traceback.clear_frames(error.__traceback__)
                            del error
                            self.worker.close()
                            self.worker=None
                            print('Object tracker process failed, using thread',flush=True)
                    traceback.print_exc()
                    epoch=-1
                    time.sleep(.1)
