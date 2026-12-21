"""Online object anchors. Metres, RGB, registered depth in mm and camera-to-world poses.
No calibration or scene state is read from disk. One active instance per family.
"""
import cv2
import numpy as np

PLANE_TOL = .027
MAX_TRACK_AGE = 9
CUP_MATCH = .055
CUP_GRACE = 4
MIN_CUP_HEIGHT = .077
CUP_SECTION = .045
DESK_MATCH = .58
KINDS = ('desk', 'chair', 'window', 'cup')
CLASSES = {'desk': [33, 15], 'chair': [19, 30, 75, 31],
           'window': [8, 63, 18], 'cup': [98, 147, 135]}
LUT = {}
for key, values in CLASSES.items():
    LUT[key] = np.isin(np.arange(256), values).astype('B')
# Screen classes from objects_rt_probe.GROUPS.
SCREEN = np.isin(np.arange(256), [74,141,143,130])
PROTECTED = np.isin(np.arange(256), [12,17,19,30,31,36,41,67,74,75,89,98,125,135,143,147]).astype('B')


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-8)


def sampled_pixels(image, mask, stride=1):
    """Keep every nth selected pixel in raster order before gathering channels."""
    indices = np.flatnonzero(mask)[::stride]
    return np.take(image.reshape(-1, 3), indices, axis=0)


def percentile_1d(values, percent):
    """Linear percentile for nonempty, finite float vectors, without sorting."""
    pos = (percent / 100) * (len(values) - 1)
    lo = int(pos)
    if pos == lo:
        return np.partition(values, lo)[lo]
    a, b = np.partition(values, (lo, lo+1))[lo:lo+2]
    weight = pos - lo
    # As in NumPy, interpolate from the closer endpoint to limit rounding.
    return a + weight*(b-a) if weight < .5 else b - (1-weight)*(b-a)


def robust_center(points):
    """Trim radial outliers without relying on the choice of world axes."""
    center=points.mean(axis=0)
    d2=np.sum((points-center)**2,axis=1)
    scale=max(float(np.median(d2))*4.,1e-7)
    weights=1./(1.+d2/scale)
    return center+np.sum((points-center)*weights[:,None],axis=0)/weights.sum()


def elongated_top(uv, heights, high):
    """An extended strip across the top suggests a screen or a carton."""
    top=uv[heights>=.9*high]
    if len(top)<64:
        return False
    # Principal spreads ignore orientation and depend less on stray depth
    # points than a bounding rectangle. A uniform 10 cm strip has ~29 mm RMS.
    top-=top.mean(0)
    minor,major=np.linalg.eigvalsh(top.T@top/len(top))
    return major>.028**2 and major>9*minor


def cup_footprint(uv, heights, high):
    """Test the measured height map of one protrusion in its local desk plane."""
    # Round to millimetres before binning to keep the cm grid stable under pose changes.
    cells=np.rint(uv*1000).astype('i')//10
    cells-=cells.min(0)
    w,h=cells.max(0)+1
    if max(w,h)>15:
        return False
    top=np.zeros((h,w),'f')
    np.maximum.at(top,(cells[:,1],cells[:,0]),heights)
    y,x=np.nonzero(top)
    if len(x)<12 or (top[y,x]>.55*high).mean()<.7:
        return False
    _,sides,_=cv2.minAreaRect(np.column_stack((x,y)).astype('f'))
    small,big=sorted(side+1 for side in sides)
    return 3<=small and big<=13.5 and big<=2.3*small and high>=.0085*big


def dilate(mask, width):
    return cv2.dilate(mask.astype('B'), np.ones((width, width), 'B')) != 0


def components(mask, minimum, limit=4):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('B'))
    for i in np.argsort(-stats[1:, 4])[:limit] + 1:
        if stats[i, 4] < minimum:
            break
        yield labels == i, stats[i]


def fit(points, up, horizontal, rng, tol=PLANE_TOL, *, cold_floor=False):
    """Constrained RANSAC then refine on inliers, not just the largest plane."""
    if len(points) < 55:
        return
    if len(points) > 850:
        points = points[rng.integers(len(points), size=850)]
    a, b, c = points[rng.integers(len(points), size=(3, 55))]
    n = np.cross(b-a, c-a)
    n /= np.maximum(1e-7, np.linalg.norm(n, axis=1, keepdims=True))
    dot = abs(n @ up)
    # A camera pitched towards the floor can start up to 60 degrees
    # away from gravity. Require broad, coherent floor support in that case.
    alignment = .5 if cold_floor else .64
    ok = (dot > alignment if horizontal else dot < .46) & (np.sum(n*n, axis=1) > .99)
    if not ok.any():
        return
    n, a = n[ok], a[ok]
    dist = abs(np.einsum('ij,kj->ik', n, points) - (n*a).sum(1)[:,None])
    support = dist < tol
    inliers = points[support[support.sum(1).argmax()]]
    if len(inliers) < max(42, len(points)*(.28 if horizontal else .19)):
        return
    center = inliers.mean(0)
    _, s, v = np.linalg.svd(inliers-center, full_matrices=False)
    if s[1] < .038*np.sqrt(len(inliers)):
        return
    normal = v[-1]
    if normal @ up < 0:
        normal = -normal
    if (normal @ up < alignment if horizontal else normal @ up > .48):
        return
    if cold_floor and normal @ up < .64 and len(inliers) < .75 * len(points):
        return
    return normal, center


class ObjectTracker:
    def __init__(self, intr):
        self.intr = list(intr)
        fx,fy,cx,cy,w,h = intr
        y,x = np.mgrid[:h//2,:w//2].astype('f')
        self.ray = np.stack(((2*x-cx)/fx,(2*y-cy)/fy,np.ones_like(x)),2)
        self.generation = 0
        self.clear()

    def clear(self):
        self.generation += 1
        # A rejected fit in one family must not consume another family's samples.
        names = ('floor', 'ceiling', 'desk', 'edge', 'chair', 'window')
        seeds = np.random.SeedSequence(37).spawn(len(names))
        self.samplers = {name: np.random.default_rng(seed)
                         for name, seed in zip(names, seeds, strict=True)}
        self.up = self.floor = self.prev = self.seq = None
        self.last_depth = self.last_gray = self.table = None
        self.normals = []
        self.tracks = {}
        self.tick = self.gravity_samples = 0

    def level(self, normal):
        # A pitched first frame can make the camera's vertical axis a poor
        # gravity prior. Let repeated, mutually consistent normals replace it.
        self.normals.append(normal)
        self.normals=self.normals[-18:]
        if self.gravity_samples and normal @ self.up < .96:
            group=np.asarray(self.normals)
            agree=(group@normal>.987)
            if agree.sum()<max(3,(group@self.up>.98).sum()+1):
                return False
            self.up=unit(group[agree].mean(0))
            self.gravity_samples=int(agree.sum())
            self.floor=self.table=None
            self.tracks.clear()
            return True
        gain = max(.04, 1/(1+self.gravity_samples))
        self.up = unit(self.up*(1-gain)+normal*gain)
        self.gravity_samples += 1
        return True

    def surface(self, mask, kind, tol=PLANE_TOL):
        # Throttle SVD/RANSAC input independently of camera resolution.
        sub = mask[::2,::2] & self.valid[::2,::2]
        points = self.xyz[::2,::2][sub]
        horizontal = kind in ('floor', 'ceiling', 'desk')
        cold = kind == 'floor' and not self.gravity_samples and len(points) >= .2 * sub.size
        return fit(points, self.up, horizontal, self.samplers[kind], tol, cold_floor=cold)

    def track(self, kind, center, right, up, dims, mask, confidence, *, support=None):
        pixels=np.count_nonzero(mask)
        if not np.isfinite(center).all() or min(dims) <= 0 or pixels<8:
            return
        prev = self.tracks.get(kind)
        dist = dict(desk=DESK_MATCH, window=.75, chair=.38, cup=CUP_MATCH)[kind]
        matched = (prev and self.tick-prev['seen'] <= MAX_TRACK_AGE
                   and np.linalg.norm(center-prev['center']) < dist
                   and abs(up@prev['up']) > .90)
        dims = np.asarray(dims,dtype='f')
        if matched:
            # A chair is directional. Negating its right axis places the
            # backrest on the front of the seat. Require a fresh association.
            if kind!='chair' and right@prev['right'] < 0:
                right = -right
            if kind in ('window','chair') and right@prev['right'] < .76:
                matched = False
        if matched:
            # Texture and furniture orientation follow the original instance.
            gain = .18 if kind!='cup' else .25
            if kind=='desk':
                gain=.22
            if kind=='window':
                gain=.48 if pixels>prev['area']*1.15 else .13
                if pixels<prev['area']*.73:
                    gain=.025
            center = (1-gain)*prev['center'] + gain*center
            dims = (1-gain)*prev['size'] + gain*dims
            up = unit(.9*prev['up']+.1*up)
            right = unit(.92*prev['right']+.08*right)
        right = unit(right-up*(right@up))
        if np.linalg.norm(right)<.99:
            return
        hits = prev['hits']+1 if matched else 1
        entry = dict(center=center, right=right, up=up, size=dims,
                     seen=self.tick, hits=hits, area=pixels,
                     first=prev['first'] if matched else self.seq)
        if kind=='desk':
            entry['support']=support
            if not matched:
                # Neither an old edge fit nor its small props belong to a new desk.
                self.table=None
                self.tracks.pop('cup',None)
                self.tracks.pop('bottle',None)
        self.tracks[kind]=entry
        if hits < (3 if kind=='cup' else 2):
            return
        self.publish(kind,entry,mask,confidence)
        return entry

    def publish(self,kind,entry,mask,confidence):
        # Visibility is per-frame. Only a full fit advances the track.
        hits=entry['hits']
        x,y,w,h = cv2.boundingRect(mask.astype('B'))
        box = [2*x,2*y,2*(x+w),2*(y+h)]
        self.active[kind] = {k:entry[k].round(6).tolist() for k in ('center','right','up','size')}
        self.active[kind].update(first=entry['first'],hits=hits,box=box,
                                 confidence=round(float(min(.99,confidence*min(1.,.6+.1*hits))),3))
        self.mask[mask] = KINDS.index(kind)+1

    def desk_patches(self, camera, support, area):
        # Compare measured points, not the filled mask or the bounding box.
        # Subsample both frames so the nearest-neighbour cost stays bounded.
        previous=self.tracks.get('desk')
        merged=cv2.morphologyEx(support.astype('B'),cv2.MORPH_CLOSE,np.ones((11,11),'B'))
        patches=[]
        for part,_ in components(merged,600*area,2):
            solid=part&support
            pts=sampled_pixels(camera,solid,4)
            if len(pts)<105*area:
                continue
            stride=(len(pts)+319)//320
            sample=pts[::stride]@self.rot.T+self.eye
            overlap=False
            if previous and previous['support'] is not None and self.tick-previous['seen']<=MAX_TRACK_AGE:
                smaller,larger=sorted((sample,previous['support']),key=len)
                distances,_=cv2.batchDistance(smaller,larger,cv2.CV_32F,
                                               normType=cv2.NORM_L2SQR,K=1)
                overlap=(distances<.055**2).mean()>.15
            patches.append((overlap,solid,pts,sample))
        # Only break ties between nearby surfaces. A distant dominant
        # component must start its own track when the view changes.
        if len(patches)==2 and not patches[0][0] and patches[1][0]:
            first,second=patches
            if np.linalg.norm(first[2].mean(0)-second[2].mean(0))<DESK_MATCH:
                patches.reverse()
        return patches

    def desk(self, depth):
        # Support counts were tuned on 320-column semantic grids. Scale
        # isotropically for smaller images, keeping physical size gates fixed.
        candidate = self.groups['desk']
        area = min(1., (candidate.shape[1]/320)**2)
        if np.count_nonzero(candidate)<650*area:
            return
        # Stay in camera coordinates through RANSAC and rectangle fitting.
        # Rounding transformed points can change inliers or flip tied edges.
        camera=self.ray.astype('f',copy=False)*depth[:,:,None]
        sub=candidate[::2,::2]&self.valid[::2,::2]
        plane=fit(camera[::2,::2][sub],self.rot.T@self.up,True,self.samplers['desk'],.023)
        if plane is None:
            return
        normal, origin = plane
        up,point=self.rot@normal,self.eye+self.rot@origin
        if not .10 < (-origin)@normal < 1.35:
            return
        if not self.level(up):
            return
        height = (point-self.floor)@up if self.floor is not None else .74
        if not .50 < height < 1.07:
            return
        signed = cv2.transform(camera,normal[None])-origin@normal
        support = candidate & (abs(signed)<.032)&self.valid
        if np.count_nonzero(support)<530*area:
            return
        # Find one physically connected patch, excluding the laptop/keyboard.
        r = unit(np.cross(normal,-origin))
        f = np.cross(r,normal)
        for overlap,solid,pts,sample in self.desk_patches(camera,support,area):
            xy = (pts-origin)@np.stack((r,f),1)
            lo,hi = np.percentile(xy,[2,98],axis=0)
            if min(hi-lo)<.18 or max(hi-lo)<.34:
                continue
            # Robust minimum rectangle in the measured plane.
            hull = xy[((xy>=lo-.025)&(xy<=hi+.025)).all(1)]
            (x,y),(w,d),angle = cv2.minAreaRect(hull.astype('f'))
            theta=np.deg2rad(angle if angle<45 else angle-90)
            if angle>=45:
                w,d=d,w
            if not (.26<w<2.9 and .16<d<1.95):
                continue
            # A clipped L-shaped surface can flip between different minimum
            # rectangles. Temper its centre with the observed support centroid.
            x,y=(np.array([x,y])+xy.mean(0))*.5
            center=point+self.rot@(r*x+f*y)
            right=self.rot@(r*np.cos(theta)+f*np.sin(theta)).astype('f')
            # Match the dominant tabletop colour. Preserve dark edges, other
            # objects, and labels whose colour disagrees with the support.
            colour=np.median(sampled_pixels(self.rgb,solid,12),axis=0)
            def similar(delta):
                return cv2.inRange(self.rgb,tuple(colour-delta),tuple(colour+delta))!=0
            edge=cv2.absdiff(self.gray,cv2.blur(self.gray,(7,7)))
            keep = dilate(solid,13)&similar(64)&(edge<33)&(abs(signed)<.03)&self.valid
            near=dilate(candidate,9)
            keep &= near
            # Extend into unlabelled, coplanar RGB-D pixels near the edge of
            # the network mask. Without depth, allow only small colour gaps.
            match=similar(29)&(edge<11)
            keep |= dilate(solid,43)&match&self.valid&(abs(signed)<.017)
            keep |= dilate(solid,11)&near&~self.valid&match
            # Do not extend the mask across the gap to a different measured patch.
            keep &= ~(support&~solid)
            keep &= cv2.LUT(self.ids,PROTECTED)==0
            if np.count_nonzero(keep)<320*area:
                continue
            if not overlap:
                self.tracks.pop('desk',None)
            recent=self.tracks.get('cup')
            obj=self.track('desk',center,right,up,[w,height,d],keep,.92,support=sample)
            if obj is not None:
                self.table_edge(keep,signed,point,up,height)
                # A keyboard can be only a few millimetres above a noisy
                # worktop. Preserve repeated dark key rows and object outlines
                # at sensor scale even when the ADE region spans both.
                nearby=dilate(keep,17)
                ridge=cv2.morphologyEx(self.gray,cv2.MORPH_BLACKHAT,np.ones((7,7),'B'))
                texture=cv2.blur((ridge>8).astype('f'),(13,13))
                keys=(texture>.125)&(self.gray>88)&nearby
                key_region=cv2.morphologyEx(keys.astype('B'),cv2.MORPH_CLOSE,np.ones((9,9),'B'))
                veto=(self.gray<colour.mean()-39)|(edge>28)|(ridge>22)
                veto|=(signed>.019)&self.valid
                veto|=dilate(key_region,3)
                self.mask[(self.mask==1)&veto]=0
                if np.count_nonzero(self.mask==1)<230*area:
                    self.mask[self.mask==1]=0
                    del self.active['desk']
                    return
                # Use current observations, never predicted desk coordinates, for small props.
                self.cup(signed,solid,up,right,support)
            elif ('cup' not in self.tracks and recent and recent.get('rim')
                  and recent['hits']>=3 and self.tick-recent['seen']==1):
                # A change of dominant patch clears both tracks. A matching
                # measured rim may start again at hit one, never publish here.
                self.cup(signed,solid,up,right,support,seed=recent)
            return

    def table_edge(self,keep,signed,point,up,height):
        # A rectangle around an L-shaped pair of desks spans empty space. Fit a
        # measured dropping edge and extend the model only behind that edge.
        support=dilate(keep,11)&(abs(signed)<.039)&self.valid
        drop=(signed<-.085)|~self.valid
        edge=support&dilate(drop,9)
        edge[:4]=edge[-4:]=False
        edge[:,:4]=edge[:,-4:]=False
        pts=sampled_pixels(self.xyz,edge)
        if len(pts)>600:
            pts=pts[::len(pts)//600+1]
        found=None
        if len(pts)>35:
            a,b=pts[self.samplers['edge'].integers(len(pts),size=(2,65))]
            ns=np.cross(b-a,up)
            ns/=np.maximum(np.linalg.norm(ns,axis=1,keepdims=True),1e-6)
            ns[(ns*(self.eye-a)).sum(1)<0]*=-1
            scores=abs(np.einsum('ij,kj->ik',ns,pts)-(ns*a).sum(1)[:,None])<.024
            scores[np.linalg.norm(b-a,axis=1)<.19]=False
            tabletop=None
            for j in np.argsort(-scores.sum(1))[:5]:
                if scores[j].sum()<28:
                    break
                front=ns[j]
                right=np.cross(up,front)
                line=pts[scores[j]]
                lo,hi=np.percentile((line-point)@right,[2,98])
                if not .29<hi-lo<2.55:
                    continue
                middle=point+right*((lo+hi)*.5)+front*np.median((line-point)@front)
                if tabletop is None:
                    tabletop=sampled_pixels(self.xyz,keep,8)
                p=tabletop-middle
                z=p[abs(p@right)<(hi-lo)*.5]@front
                if len(z)<32 or (z<-.055).mean()<.42:
                    continue
                d=np.clip(-percentile_1d(z,3),.36,.92)
                center=middle-front*d*.5
                dims=np.float32([hi-lo+.04,height,d])
                # The minimum depth clamp, an edge-on view or a large
                # amount of tabletop in front makes a competing fit suspect.
                suspect=d<=.36 or (self.eye-middle)@front<.10 or (z>.08).mean()>.22
                found=self.stabilize_table((center,right,dims),pts,point,up,suspect)
                break
        prev=self.table
        if found:
            self.table=(*found,self.tick)
        elif not prev or self.tick-prev[3]>3 or np.linalg.norm(prev[0]-point)>.8:
            return
        center,right,dims,_=self.table
        refined=self.near_edge(support,signed,point,up,center,right,dims)
        if refined is not None:
            center,right,dims=refined
        right=unit(right-up*(right@up))
        self.active['desk']['model']=dict(center=center.tolist(),right=right.tolist(),
                                          up=up.tolist(),size=dims.tolist())

    def stabilize_table(self,found,pts,point,up,suspect):
        """Associate measured front edges before smoothing the mesh rectangle."""
        if self.table is None:
            return found
        center,right,dims=found
        old,axis,size,seen=self.table
        age=self.tick-seen
        if age>=7:
            return found
        front=np.cross(axis,up)
        if right@axis<.94:
            # A short perpendicular segment on an L-shaped desk can win
            # RANSAC. Reuse the long side only with current edge evidence.
            if age>4 or not (suspect or dims[0]<size[0]*.65):
                return found
            middle=old+front*(size[2]*.5)
            x=(pts-middle)@axis
            z=(pts-middle)@front
            hits=(abs(x)<size[0]*.5)&(abs(z)<.03)
            if (np.count_nonzero(hits)<22 or np.ptp(x[hits])<=.22
                    or (self.eye-middle)@front<=.08):
                return found
            center=old+up*((point-old)@up)+front*np.median(z[hits])
            right,dims=axis,size
        # Even a clipped span can match the same front face. Reduce the
        # influence of a shortened observation on the drawer position.
        delta=center-old
        offset=delta@front+.5*(dims[2]-size[2])
        if abs(offset)>=.10 or abs(delta@axis)>=.5*(dims[0]+size[0])-.12:
            return center,right,dims
        gain=.05 if dims[0]<size[0]*.8 else .20
        return old+gain*delta,unit(.75*axis+.25*right),size+gain*(dims-size)

    def near_edge(self,support,signed,point,up,center,right,dims):
        # A measured drop outside a narrow border of still-valid desk
        # samples distinguishes the near lip from a hole on the tabletop.
        right=unit(right-up*(right@up))
        front=np.cross(right,up)
        w,h,d=dims
        middle=center+front*(d*.5)
        lip=support&dilate((signed<-.04)|~self.valid,5)
        lip&=dilate((signed<-.085)&self.valid,23)
        lip[:3]=lip[-3:]=False
        lip[:,:3]=lip[:,-3:]=False
        points=sampled_pixels(self.xyz,lip)-middle
        x,z=points@right,points@front
        close=(abs(x)<w*.5+.03)&(abs(z)<.115)
        if np.count_nonzero(close)<30:
            return None
        x,z=x[close],z[close]
        vx,vz,cx,cz=cv2.fitLine(np.column_stack((x,z)).astype('f'),
                                cv2.DIST_HUBER,.008,.001,.001).ravel()
        if abs(vx)<.93:
            return None
        slope=vz/vx
        residual=z-slope*x
        good=abs(residual-(cz-slope*cx))<.012
        if good.mean()<.65 or np.ptp(x[good])<max(.135,.18*w):
            return None
        # Bound both the midpoint adjustment and the extrapolation at
        # the ends. Refine the emitted mesh only, never accumulate offsets.
        extension=percentile_1d(residual[good],75)
        if not .002<extension<.10 or abs(slope)*w*.5+extension>.16:
            return None
        axis=unit(right+front*slope)
        direction=np.cross(axis,up)
        depth=d+extension
        middle=middle+front*extension+up*((point-middle)@up)
        return middle-direction*(depth*.5),axis,np.array([w,h,depth],dtype='f')

    def cup_blobs(self, zone, signed, up):
        # At the lower cut a handle or a nearby pen may join the mug to
        # the rest of a desk organizer. Look also for a closed raised rim.
        elevated=zone&(signed>CUP_SECTION)&(signed<.18)
        opened=cv2.morphologyEx(elevated.astype('B'),cv2.MORPH_OPEN,np.ones((3,3),'B'))
        prev=self.tracks.get('cup')
        for blob,stats in components(opened,20,28):
            if stats[2]<=52:
                yield blob,stats,None
            elif prev and prev['hits']>=3 and self.tick-prev['seen']<=CUP_GRACE:
                # A high depth bridge can join the top to a taller object.
                # Recheck a lower section only for an established cup.
                split=(blob&(signed<.16)).astype('B')
                split=cv2.morphologyEx(split,cv2.MORPH_OPEN,np.ones((3,3),'B'))
                for part,box in components(split,20):
                    yield part,box,None
        # The higher section can break at a shallow or poorly measured
        # rim. Both sections still need a closed contour and a measured wall.
        for cut in (.07,.05):
            yield from self.cup_rims(elevated&(signed>cut),zone,signed,up)

    def cup_rims(self,section,zone,signed,up):
        contours,tree=cv2.findContours(section.astype('B'),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
        if tree is None:
            return
        holes=(c for c,link in zip(contours,tree[0],strict=True)
               if link[3]>=0 and len(c)>=16)
        for contour in sorted(holes,key=len,reverse=True)[:8]:
            x,y,w,h=cv2.boundingRect(contour)
            if not (5<=h<=w<=48 and h>=.3*w):
                continue
            u,v=contour[:,0].T
            rim=self.xyz[v,u]-signed[v,u,None]*up
            center=robust_center(rim)
            radius=np.linalg.norm(rim-center,axis=1)
            if not .025<np.median(radius)<.055 or percentile_1d(radius,90)>.065:
                continue
            # Recover the connected lower wall within a cup-sized radius.
            region=np.s_[max(0,y-max(h,w//2)):y+h+w,max(0,x-w):x+2*w]
            delta=self.xyz[region]-signed[region][...,None]*up-center
            wall=zone[region]&(signed[region]>.025)&(signed[region]<.18)
            wall&=np.linalg.norm(delta,axis=2)<.055
            for part,_ in components(wall,20,1):
                blob=np.zeros_like(zone)
                blob[region]=part
                yield blob,(*cv2.boundingRect(blob.astype('B')),part.sum()),center

    def broad_rim(self,blob,center,up,signed,high,box):
        # The radius cut in cup_rims can turn a hole in a broad shelf
        # into a compact wall. Check for a continuation outside the cut.
        x,y,w,h,area=box
        region=np.s_[max(0,y-h):y+2*h,max(0,x-w):x+2*w]
        z=signed[region]
        delta=self.xyz[region]-z[...,None]*up-center
        d2=np.einsum('ijk,ijk->ij',delta,delta)
        top=self.valid[region]&(abs(z-high)<.025)&(d2<.105**2)
        outside=top&(d2>=.055**2)
        if np.count_nonzero(outside)<area*.5:
            return False
        # Exclude disconnected clutter and thin handles. A broad top
        # extends in both desk directions, even when the camera rolls.
        n,labels=cv2.connectedComponents(top.astype('B'))
        linked=np.zeros(n,bool)
        linked[labels[top&blob[region]]]=True
        points=delta[outside&linked[labels]]
        if len(points)<area*.5:
            return False
        points-=points.mean(0)
        return np.linalg.eigvalsh(points.T@points/len(points))[1]>.035**2

    def low_platform(self,center,region,signed,up,level,high,area):
        # A short block on a power strip can reach cup height above the desk.
        # Look for a broad, flat step beneath it, not just the lower sidewall.
        z=signed[region]-level
        low=self.valid[region]&(z>.018)&(z<CUP_SECTION)
        if np.count_nonzero(low)<area:
            return False
        delta=self.xyz[region]-center-z[...,None]*up
        d2=np.einsum('ijk,ijk->ij',delta,delta)
        for patch,_ in components(low&(d2<.055**2),area,1):
            if not np.any(patch&(d2<.02**2)):
                return False
            heights=z[patch]
            step=np.median(heights)
            return high-level-step<=MIN_CUP_HEIGHT and np.median(abs(heights-step))<.006
        return False

    def bottle_cap(self,center,up,signed,level,high,radius):
        # A transparent neck can disappear in depth, leaving two separate
        # returns. Look above the same footprint, even across a gap.
        start=max(.18,high+.07)
        band=self.valid&(signed>level+high+.02)&(signed<level+.32)
        idx=np.flatnonzero(band)
        dz=np.take(signed,idx)-level
        delta=np.take(self.xyz.reshape(-1,3),idx,axis=0)-center-dz[:,None]*up
        near=np.einsum('ij,ij->i',delta,delta)<min(radius,.045)**2
        cap=near&(dz>start)
        count=np.count_nonzero(cap)
        if count<16 or np.count_nonzero(near&(dz<start-.01))>.25*count:
            return False
        # Reject a narrow, roughly centred cap. A neighbouring object or
        # a continuing vertical return above the rim is insufficient.
        patch=delta[cap]
        spread=np.linalg.norm(patch.std(0))
        return (.006<spread<.018 and np.linalg.norm(patch.mean(0))<.033
                and dz[cap].std()<.02)

    def cup(self, signed, desk, up, right, support, *, seed=None):
        prev=seed or self.tracks.get('cup')
        candidate=None if seed is not None else self.find_cup(signed,desk,up,prev)
        if (candidate is None and prev and prev.get('rim')
                and self.tick-prev['seen']<=CUP_GRACE and up@prev['up']>.90):
            # A keyboard can split the desk labels without hiding the cup.
            # Only a fresh, matching rim may use the other measured patches.
            candidate=self.find_cup(signed,support,up,prev,recheck=True)
            if (candidate is None and seed is None and prev['hits']>=2
                    and self.tick-prev['seen']==1):
                candidate=self.find_cup(signed,support,up,prev,recheck=True,bridge=True)
        if candidate is not None:
            base,width,height,mask,rim=candidate
            self.track('cup',base,right,up,[width,height,width],mask,.79)
            entry=self.tracks.get('cup')
            if entry and entry['seen']==self.tick:
                # Re-enable split-patch checks only after a main-patch hit.
                entry['rim']=rim and seed is None

    def find_cup(self, signed, desk, up, prev, *, recheck=False, bridge=False):
        # A compact object protruding above, and supported by, the worktop.
        zone=dilate(desk,83)&self.valid
        r,g,b=cv2.split(self.rgb)
        blue=(cv2.subtract(b,r)>26)&(cv2.subtract(b,g)>14)&(r<115)
        evidence=self.groups['cup']|blue
        if recheck and bridge:
            # Only bridge short dips in the 55 mm section. Every contour
            # pixel must still have a measured return above 45 mm.
            section=(zone&(signed>.055)&(signed<.18)).astype('B')
            closed=cv2.morphologyEx(section,cv2.MORPH_CLOSE,np.ones((3,3),'B'))
            section=zone&(signed>.045)&(signed<.18)&(closed!=0)
            blobs=self.cup_rims(section,zone,signed,up)
        elif recheck:
            # Depth noise can break the loop at either standard section.
            # Probe 5 mm above and below each, with no colour-only fallback.
            elevated=zone&(signed<.18)
            blobs=(item for cut in (.075,.065,.055,.045)
                   for item in self.cup_rims(elevated&(signed>cut),zone,signed,up))
        else:
            blobs=self.cup_blobs(zone,signed,up)
        candidates=[]
        for blob,(x,y,w,h,area),rim in blobs:
            if w>52 or h>70 or w<4 or h<5 or h<.66*w:
                continue
            # Limit per-candidate gathers and morphology to the component
            # and the four-pixel halo needed by the widest label dilation.
            crop=np.s_[max(0,y-4):y+h+4,max(0,x-4):x+w+4]
            patch=blob[crop]
            heights=signed[crop][patch]
            if heights.min()>.078:
                continue
            high=percentile_1d(heights,94)
            if high<=MIN_CUP_HEIGHT:
                continue
            points=self.xyz[crop][patch]
            base=points-heights[:,None]*up
            med=robust_center(base)
            err=np.linalg.norm(base-med,axis=1)
            rad=percentile_1d(err,86)
            if not .012<rad<.068 or high<rad*1.85:
                continue
            # A partial depth return at the bottom of a tall bottle can
            # resemble a short cup. Look above it for a continuing silhouette.
            above=self.groups['cup'][max(0,y-h):y,x:x+w]
            if above.size and np.count_nonzero(above)>.30*w*h:
                continue
            # A patch of colour alone cannot substitute for a lower wall.
            if (heights>high*.51).mean()<.41 or (heights<high*.6).mean()<=.1:
                continue
            # Reject flat patches or truncated tops of larger items.
            if np.count_nonzero(zone[crop]&(signed[crop]>=.18)&dilate(patch,7))>area*.12:
                continue
            front=unit(self.eye-med-up*((self.eye-med)@up))
            uv=(base-med)@np.stack((np.cross(up,front),front),1)
            # Blue screens can pass the colour fallback. Apply this check
            # to both detection paths unless a closed rim was measured.
            if rim is None and elongated_top(uv,heights,high):
                continue
            shape=rad>=.026 and cup_footprint(uv,heights,high)
            minimum=max(7,area*.105)
            labeled=np.count_nonzero(evidence[crop]&patch)>=minimum
            if not shape and (rim is not None or not labeled):
                continue
            # A small blue screen corner can survive the elongated edge
            # test. Keep independent geometric evidence on a real cup.
            if not shape and np.count_nonzero(SCREEN[self.ids[crop][patch]])>area*.5:
                continue
            if rim is not None and self.broad_rim(blob,rim,up,signed,high,(x,y,w,h,area)):
                continue
            center=med-front*.016 if rim is None else rim
            # Refine the contact with the centre of the measured label.
            if rim is None and labeled:
                label=blue[crop]&dilate(patch,9)&zone[crop]&(signed[crop]>.027)&(signed[crop]<.18)
                if 12<np.count_nonzero(label)<area*1.6:
                    mark=robust_center(self.xyz[crop][label])
                    mark-=up*((mark-med)@up)
                    adjusted=mark-front*.026
                    # A few blue pen tips can pull the axis off a holder.
                    # A weak mark needs a lower wall within one grid cell
                    # of the fitted radius. A flat can lid can stand alone.
                    supported=np.count_nonzero(blue[crop]&patch)>=minimum
                    if not supported:
                        wall=base[heights<high*.6]
                        inside=np.linalg.norm(wall-adjusted,axis=1)<rad+.01
                        supported=np.count_nonzero(inside)*2>=len(wall)
                    if supported:
                        center=adjusted
                    elif not shape or np.count_nonzero(abs(heights-high)<.005)<area*.1:
                        continue
                elif not shape and np.count_nonzero(self.groups['cup'][crop]&patch)<area*.34:
                    continue
            projected=(center-self.eye)@self.rot
            if projected[2]<=0:
                continue
            fx,fy,cx,cy=self.intr[:4]
            i,j=np.rint((projected[:2]/projected[2]*[fx,fy]+[cx,cy])/2).astype(int)
            if not (0<=i<desk.shape[1] and 0<=j<desk.shape[0]):
                continue
            region=np.s_[max(0,j-12):j+13,max(0,i-12):i+13]
            local=desk[region]
            if recheck or not labeled:
                local=local&(np.linalg.norm(self.xyz[region]-center,axis=2)<.11)
            if np.count_nonzero(local)<18:
                continue
            # Keep the foot on the observed local desk patch. Slightly
            # different levels occur on adjacent desks fitted as one plane.
            level=np.median(signed[region][local])
            center+=up*level
            if (rim is None and high-level<MIN_CUP_HEIGHT+CUP_SECTION
                    and self.low_platform(center,region,signed,up,level,high,area)):
                continue
            if high-level<.14:
                # A transparent bottle's cap can leave the depth image
                # before the base. Only a measured cap refreshes the veto.
                if self.bottle_cap(center,up,signed,level,high-level,rad):
                    self.tracks['bottle']=dict(seen=self.tick,center=center)
                    continue
                bottle=self.tracks.get('bottle')
                if (bottle and self.tick-bottle['seen']<=CUP_GRACE
                        and np.linalg.norm(center-bottle['center'])<CUP_MATCH):
                    continue
            # Allow a brief gap before switching a confirmed cup to a
            # different prop. No prediction is published during the gap.
            distance=np.linalg.norm(center-prev['center']) if prev else np.inf
            nearby=distance<CUP_MATCH
            if prev and prev['hits']>=3 and self.tick-prev['seen']<=CUP_GRACE and not nearby:
                continue
            if recheck and (distance>.03 or abs(high+.008-prev['size'][1])>.025):
                continue
            score=(nearby,shape,rim is not None,labeled,area)
            candidates.append((score,center,blob,float(high),float(rad),rim is not None))
        if candidates:
            _,base,blob,h,r,open_rim=max(candidates,key=lambda c:c[0])
            width=np.clip(2*r+.012,.069,.098)
            mask=self.cup_mask(base,up,zone,signed,blob,width,h,open_rim)
            if mask is not None:
                return base,width,h+.008,mask,open_rim

    def cup_mask(self,base,up,zone,signed,blob,width,height,open_rim):
        # Include the lower wall below the segmentation cut, excluding the desk.
        lower=dilate(blob,21)&zone&(signed>.018)&(signed<=CUP_SECTION)
        y,x=np.nonzero(blob|lower)
        delta=self.xyz[y,x]-base
        lateral=delta-(delta@up)[:,None]*up
        keep=np.linalg.norm(lateral,axis=1)<width*.65
        if not open_rim:
            # A depth bridge to the background behind a can may appear
            # taller than its front. Do not clip a measured open rim.
            facing=keep&((lateral@(self.eye-base))>0)
            if np.count_nonzero(facing)>=20:
                ceiling=percentile_1d(signed[y[facing],x[facing]],90)+.008
                if .7*height<ceiling<height:
                    keep&=signed[y,x]<=ceiling
        measured=np.zeros_like(blob)
        measured[y[keep],x[keep]]=True
        body=cv2.morphologyEx(measured.astype('B'),cv2.MORPH_OPEN,np.ones((3,3),'B'))
        for part,_ in components(body,12,1):
            # Restore contour pixels only where this frame has cup depth.
            return dilate(part,3)&measured
        return None

    def chair_model(self, obj, comp, offset, tone):
        """Fit the mesh laterally, without moving the tracked seat or its fabric."""
        if not (comp[:,0].any() or comp[:,-1].any()):
            return {}
        center,right,up = obj['center'],obj['right'],obj['up']
        width,height,_ = obj['size']
        front = np.cross(right,up)
        # Project the visible middle of the back onto the model's tilted
        # front face (objects_rt.js). The sensor often loses depth near a
        # side edge before the colour contour leaves the image.
        rise = np.clip(height-obj['seatHeight'],.37,.66)
        normal = front*np.cos(.12)+up*np.sin(.12)
        face = center+up*(.5*rise+.03)-front*.225+normal*.045
        same = abs(self.gray.astype('f')-tone) < max(36,tone*.45)
        v,u = np.nonzero(comp & same & ((abs(offset)<.075) | ~self.valid))
        rays = self.dirs[v,u]
        den = rays@normal
        ok = den < -.25
        hits = self.eye+rays[ok]*(((face-self.eye)@normal)/den[ok])[:,None]-face
        x = hits@right
        mid = (abs(hits@up) < .32*rise) & (abs(x) < .85*width)
        if mid.sum()<100:
            return
        lo,hi = np.percentile(x[mid],[3,97])
        if hi-lo < .55*width:
            return
        # Never infer a smaller chair from a censored silhouette.
        full = .96*min(.66,width+.045)
        c0,c1 = np.percentile(u[ok][mid],[2,98])
        left,right_edge = c0<3, c1>=comp.shape[1]-3
        dx = (lo+hi)*.5
        if left and right_edge:
            return
        if left != right_edge and hi-lo<full:
            # Only one lateral boundary is visible. Keep the tracked width
            # and limit any correction towards the unmeasured side.
            shift = hi-full*.5 if left else lo+full*.5
            dx = np.clip(shift,-.05*width,.05*width)
        if abs(dx) > .28*width:
            return
        size = obj['size'].copy()
        size[0] = min(.615,max(width,(hi-lo+.04)/.96-.045))
        return {'center': (center+right*dx).tolist(), 'size': size.tolist()}

    def visible_back(self, previous, normal, point, support, area):
        """Current measured backrest pixels when the known seat is below the image."""
        if (previous is None or previous['hits'] < 3 or 'back' not in previous
                or self.tick-previous['seen'] > MAX_TRACK_AGE):
            return
        seat = previous['center']
        cam = (seat-self.eye) @ self.rot
        _,fy,_,cy,_,h = self.intr
        if cam[2] <= .2 or fy*cam[1] < (h-cy)*cam[2]:
            return
        old_normal,old_point,tone = previous['back']
        if normal @ old_normal < .96 or abs((old_point-point) @ normal) > .07:
            return
        # Intersect current semantic and measured plane support with the
        # last observed back. Never extrapolate into a depth hole or occluder.
        v,u = np.nonzero(support)
        p = self.xyz[v,u]
        x = (p-seat) @ previous['right']
        y = (p-seat) @ previous['up']
        width,height,_ = previous['size']
        keep = ((abs(x) < .58*width) & (y > .06) & (y < height-previous['seatHeight']+.045)
                & (abs((p-old_point) @ old_normal) < .065)
                & (abs(self.gray[v,u].astype('f')-tone) < max(44,tone*.58)))
        if np.count_nonzero(keep) < max(500,.25*area) or np.ptp(x[keep]) < .16 or np.ptp(y[keep]) < .12:
            return
        mask = np.zeros_like(support)
        mask[v[keep],u[keep]] = True
        return mask

    def chair_sides(self,depth,seat,axes,width,lateral,rise,tone,cushion):
        # Require a measured side post or an elevated chair-labelled pad.
        # Neither additional support nor a projected gap can confirm a seat.
        chair=self.groups['chair']
        free=(self.mask==0)&~cushion
        similar=abs(self.gray.astype('f')-tone)<max(48,tone*.58)
        right,up,front=axes
        along=cv2.transform(self.xyz,front[None])-seat@front
        band=abs(abs(lateral)-min(.32,width*.5+.04))<.06
        band&=(rise>-.045)&(rise<.285)&(along>-.15)&(along<.105)
        # Uprights are often labelled as the wall or floor seen around them.
        allowed=chair|(self.ids==0)|(self.ids==3)
        band&=self.valid&free&similar&allowed
        if np.count_nonzero(band&(rise>.105))<18:
            return
        # A measured sample anywhere in a mask texel vetoes projection.
        h,w=chair.shape
        empty=cv2.dilate(depth,np.ones((2,2),'B'),anchor=(0,0))[:2*h:2,:2*w:2]==0
        holes=empty&free&similar&(allowed|(self.ids==33))
        # Intersect only missing rays with the chair mesh's nominal pad plane.
        arm_height=.19
        v,u=np.nonzero(holes)
        rays=self.dirs[v,u]
        origin=self.eye-seat
        den=rays@up
        dist=(arm_height-origin@up)/np.minimum(den,-.1)
        p=origin+rays*dist[:,None]
        x,z=p@right,p@front
        within=(den<-.2)&(dist>.25)&(dist<4)&(abs(z+.035)<.14)
        projected=False
        for sign in (-1,1):
            side=band&(sign*lateral>0)
            upper=side&(rise>.105)
            if np.count_nonzero(upper)<18:
                continue
            top=upper&(rise>.14)
            if (np.count_nonzero(top&chair)<16 and
                    (np.count_nonzero(top)<8 or np.count_nonzero(side&(rise<.05))<20)):
                continue
            mid=np.median(lateral[upper])
            side&=abs(lateral-mid)<.06
            for part,_ in components(side,14):
                if np.count_nonzero(part&upper)>6 or np.count_nonzero(part&chair)>.5*part.sum():
                    cushion|=part

            # Dark pads often return no infrared depth. Only consider a
            # bounded colour-matched hole touching this frame's upper support.
            upper&=cushion
            if not upper.any():
                continue
            keep=within&(abs(x-mid)<.055)
            pad=np.zeros_like(chair)
            pad[v[keep],u[keep]]=True
            touch=dilate(upper,9)
            for part,_ in components(pad,20,2):
                if np.count_nonzero(part&touch)<5:
                    continue
                # Reject an arbitrary slice out of a much larger dropout.
                rim=dilate(part,5)&~part
                count=np.count_nonzero(rim)
                if (not count or np.count_nonzero(rim&self.valid)<.45*count
                        or np.count_nonzero(rim&holes)>.22*count):
                    continue
                pick=part[v,u]
                if np.ptp(z[pick])<.08 or np.ptp(x[pick])<.03:
                    continue
                cushion|=part
                projected=True
        return arm_height if projected else None

    def chair(self,depth):
        chair=self.groups['chair']
        if np.count_nonzero(chair)<850:
            return
        previous=self.tracks.get('chair')
        partial=None
        human=self.ids==12
        for comp,(x,y,w,h,area) in components(chair,830,3):
            if h<30 or w<27:
                continue
            # When a person overlaps the seat the semantic component can
            # include their legs. Abstain before fitting any chair geometry.
            overlap=human[max(0,y-8):y+h+8,max(0,x-8):x+w+8]
            if np.count_nonzero(overlap)>.06*area:
                continue
            # Vertical back plane separates the seat from the wall and floor.
            plane=self.surface(comp,'chair',.045)
            if plane is None:
                continue
            normal,point=plane
            if normal@(self.eye-point)<0:
                normal=-normal
            up=self.up
            right=unit(np.cross(up,normal))
            front=np.cross(right,up)
            offset=cv2.transform(self.xyz,normal[None])-point@normal
            support=comp&self.valid&(abs(offset)<.065)
            if np.count_nonzero(support)<area*.17:
                continue
            if partial is None and y+h==chair.shape[0]:
                partial=self.visible_back(previous,normal,point,support,area)
            pts=sampled_pixels(self.xyz,support,3)-point
            lo,hi=np.percentile(pts@np.stack((right,up),1),[2,98],axis=0)
            width,back=hi-lo
            if not (.22<width<.88 and .22<back<.92):
                continue
            top=point+right*float((hi[0]+lo[0])*.5)+up*float(hi[1])
            if self.floor is not None and not .72<(top-self.floor)@up<1.45:
                continue
            height=float((top-self.floor)@up) if self.floor is not None else back+.47
            seat=top-up*float(np.clip(back,.34,.66))+front*.21
            if self.floor is not None and not .26<(seat-self.floor)@up<.66:
                continue
            # A screen standing on a worktop is frequently labelled chair.
            if 'desk' in self.active:
                table=self.tracks['desk']
                if (seat-table['center'])@table['up']>-.09:
                    continue
            elif self.floor is None:
                # At cold start there may be neither a floor nor a confirmed
                # table. Reject screens whose apparent seat is at desk level.
                table=self.groups['desk']&self.valid
                if np.count_nonzero(table)>350:
                    levels=sampled_pixels(self.xyz,table,9)@up
                    if np.count_nonzero(abs(levels-seat@up)<.105)>.33*len(levels):
                        continue
            if self.floor is None and np.count_nonzero(comp&(self.ids==75))<180 and area<4000:
                continue
            pts=self.xyz-seat
            rise=cv2.transform(pts,up[None])
            seat_patch=(abs(rise)<.105)&(offset>.075)&(offset<.64)
            seat_pixels=np.count_nonzero(seat_patch&comp&self.valid)
            # Floor height plus a swivel-chair label also fits monitor stands.
            # A new or refreshed track needs a currently measured seat.
            if seat_pixels<115:
                continue
            inside=comp&self.valid&(abs(offset)<.075)
            tone=np.median(self.gray[inside][::6])
            lateral=cv2.transform(pts,right[None])
            cushion=comp&self.valid&(abs(lateral)<max(.245,width*.60))
            cushion&=inside|seat_patch
            cushion&=abs(self.gray.astype('f')-tone)<max(44,tone*.58)
            if np.count_nonzero(cushion)<500:
                continue
            arm=self.chair_sides(depth,seat,(right,up,front),max(.41,width),
                                 lateral,rise,tone,cushion)
            obj=self.track('chair',seat,right,up,[max(.41,width),height,.46],cushion,.87)
            if obj is not None:
                if arm is not None:
                    self.active['chair']['armHeight']=arm
                foot=(obj['center']-self.floor)@obj['up'] if self.floor is not None else .46
                obj['seatHeight']=float(np.clip(foot,.32,.61))
                self.active['chair']['seatHeight']=obj['seatHeight']
                obj['back']=(normal,point,tone)
                obj['model']=self.chair_model(obj,comp,offset,tone)
                self.active['chair']['model']=obj['model']
            return
        if partial is not None and previous is not None:
            self.publish('chair',previous,partial,.6)
            self.active['chair'].update(seatHeight=previous['seatHeight'],partial='back',
                                        model=previous['model'])

    def window(self):
        win=self.groups['window']
        if np.count_nonzero(win)<1050:
            return
        # Break thin glare bridges across mullions before measuring each pane.
        bright=(self.gray>96)
        bright=cv2.morphologyEx(bright.astype('B'),cv2.MORPH_OPEN,np.ones((5,5),'B'))
        prev=self.tracks.get('window')
        choices=[]
        for opening,(x,y,w,h,area) in components(bright,770,6):
            if min(w,h)<30 or area<w*h*.61 or np.count_nonzero(opening&(self.ids==8))<area*.15:
                continue
            # A component spanning both edges has no measurable opening.
            # A clipped pane needs a prior observation of its full extent.
            if w==win.shape[1] or h==win.shape[0]:
                continue
            clipped = x==0 or y==0 or x+w==win.shape[1] or y+h==win.shape[0]
            if clipped and prev is None:
                continue
            if np.mean(self.gray[opening]>191)<.21:
                continue
            ring=dilate(opening,19)&~opening
            plane=self.surface(ring,'window',.045)
            if plane is None:
                continue
            normal,point=plane
            if normal@(self.eye-point)<0:
                normal=-normal
            right=unit(np.cross(self.up,normal))
            up=np.cross(normal,right)
            rays=sampled_pixels(self.dirs,opening,5)
            den=rays@normal
            if percentile_1d(den,90)>-.28:
                continue
            hits=self.eye+rays*(((point-self.eye)@normal)/den)[:,None]
            lo,hi=np.percentile((hits-point)@np.stack((right,up),1),[1,99],axis=0)
            width,height=hi-lo
            center=point+right*float(np.mean([lo[0],hi[0]]))+up*float(np.mean([lo[1],hi[1]]))
            if not (.29<width<3.4 and .29<height<2.6 and .34<width/height<4.3):
                continue
            if self.floor is not None and (center-self.floor)@self.up<.91:
                continue
            score=float(area)
            if clipped and prev is not None:
                # Match the observed fragment in the prior plane instead of
                # shrinking the physical opening as it leaves the frame.
                axes = np.stack((prev['right'],prev['up']),1)
                uv = (hits-prev['center'])@axes
                if (right@prev['right'] < .9 or up@prev['up'] < .9
                        or abs((point-prev['center'])@normal) > .1
                        or np.mean((abs(uv) <= prev['size'][:2]*.5+.06).all(1)) < .85):
                    continue
                center,right,up=prev['center'],prev['right'],prev['up']
                width,height=prev['size'][:2]
            if prev and np.linalg.norm(center-prev['center'])<.47:
                score*=3
            if x==0 or x+w==win.shape[1]:
                score*=.52
            choices.append((score,center,right,up,[width,height,.045],opening))
        if not choices:
            # Dim/night windows: the bright-pane detector has nothing to open.
            # The semantic pane label still gives a measured opening when its
            # boundary supports a stable plane and plausible metric extent.
            # Only the top may be cropped (camera tilted up); side/bottom crop
            # would invent an unobserved frame edge.
            opening=(self.ids==8)
            ys,xs=np.nonzero(opening)
            if len(xs)>=1050:
                x0,x1=int(xs.min()),int(xs.max())+1
                y0,y1=int(ys.min()),int(ys.max())+1
                w,h=x1-x0,y1-y0
                area=len(xs)
                intact=x0>0 and x1<win.shape[1] and y1<win.shape[0]
                dim=float(np.mean(self.gray[opening]))<110.
                if ((intact or (y0==0 and x0>0 and x1<win.shape[1] and y1<win.shape[0]))
                        and dim and min(w,h)>=30 and area>=w*h*.61):
                    ring=((dilate(opening.astype('B'),19)>0)&~opening).astype(bool)
                    plane=self.surface(ring,'window',.045)
                    if plane is not None:
                        normal,point=plane
                        if normal@(self.eye-point)<0:
                            normal=-normal
                        right=unit(np.cross(self.up,normal))
                        up=np.cross(normal,right)
                        if prev is not None and prev.get('right') is not None:
                            # A thin ring around a dim window can pick a slightly
                            # different plane tilt per frame, tilting the
                            # projected rectangle. Keep the first well-measured
                            # orientation only while it still agrees with the
                            # current world up; moving the camera can relocalize
                            # gravity and must not leave a stale tilted basis.
                            keep_right=np.asarray(prev['right'])
                            keep_up=np.asarray(prev['up'])
                            if (abs(float(keep_right@self.up))<.2
                                    and float(keep_up@self.up)>.8):
                                right=keep_right
                                up=keep_up
                                normal=unit(np.cross(right,up))
                                pts=self.xyz[::2,::2][ring[::2,::2]&self.valid[::2,::2]]
                                if len(pts)>=20:
                                    point=normal*float(np.median(pts@normal))
                        rays=sampled_pixels(self.dirs,opening,5)
                        den=rays@normal
                        if percentile_1d(den,90)<=-.28:
                            hits=self.eye+rays*(((point-self.eye)@normal)/den)[:,None]
                            lo,hi=np.percentile((hits-point)@np.stack((right,up),1),[1,99],axis=0)
                            width,height=hi-lo
                            center=point+right*float(np.mean([lo[0],hi[0]]))+up*float(np.mean([lo[1],hi[1]]))
                            if (.29<width<3.4 and .29<height<2.6 and .34<width/height<4.3
                                    and (self.floor is None or (center-self.floor)@self.up>=.91)):
                                choices.append((float(area),center,right,up,[width,height,.045],opening))
        if choices:
            _,center,right,up,size,opening=max(choices,key=lambda c:c[0])
            # Project the complete pane; segmentation holes inside the glass
            # are common. Measured foreground still wins the depth test.
            hit=self.track('window',center,right,up,size,dilate(opening,15),.87)
            if hit:
                half=hit['size'][:2]*.5+.065
                corners=(hit['center']+np.float32([[-1],[-1],[1],[1]])*half[0]*hit['right']
                         +np.float32([[-1],[1],[1],[-1]])*half[1]*hit['up'])
                cam=(corners-self.eye)@self.rot
                if cam[:,2].min()>.2:
                    fx,fy,cx,cy=self.intr[:4]
                    uv=(cam[:,:2]/cam[:,2:]*[fx,fy]+[cx,cy])*.5
                    projected=np.zeros_like(self.mask)
                    cv2.fillConvexPoly(projected,np.rint(uv).astype('i'),1)
                    self.mask[(projected!=0)&(self.mask==0)]=3

    def update(self,rgb,depth,T,ids,seq,good=True,reset=False):
        T=np.asarray(T,dtype='f')
        eye,rot=T[:3,3],T[:3,:3]
        jump=self.prev is not None and (np.linalg.norm(eye-self.prev[:3,3])>.63
              or np.trace(rot.T@self.prev[:3,:3])<2.04 or seq<=self.seq)
        # A new room may reuse the old pose origin without a tracking reset.
        probe=depth[::12,::12]
        gray=cv2.cvtColor(rgb[::12,::12],cv2.COLOR_RGB2GRAY)
        if self.last_depth is not None:
            valid=(probe>0)&(self.last_depth>0)
            changed=valid&(cv2.absdiff(probe,self.last_depth)>450)
            jump|=changed.sum()>max(40,.62*valid.sum()) and cv2.absdiff(gray,self.last_gray).mean()>42
        if reset or jump or not good or not np.isfinite(T).all():
            self.clear()
        self.tick+=1
        self.active={}
        self.mask=np.zeros(ids.shape,'B')
        if good and np.isfinite(T).all():
            self.prev,self.seq=T.copy(),int(seq)
            self.last_depth,self.last_gray=probe.copy(),gray
            self.eye,self.rot=eye,rot
            if self.up is None:
                self.up=-rot[:,1].copy()
            self.ids=ids
            self.rgb=cv2.resize(rgb,ids.shape[::-1],interpolation=cv2.INTER_AREA)
            self.gray=cv2.cvtColor(self.rgb,cv2.COLOR_RGB2GRAY)
            self.groups={k:cv2.LUT(ids,v)!=0 for k,v in LUT.items()}
            self.dirs=cv2.transform(self.ray,rot)
            z=depth[::2,::2][:ids.shape[0],:ids.shape[1]]*.001
            self.valid=(z>.22)&(z<6)
            z=z.astype('f')
            self.xyz=self.eye+self.dirs*z[:,:,None]
            for label in (3,5):
                if np.count_nonzero(ids==label)>700:
                    plane=self.surface(ids==label,'floor' if label==3 else 'ceiling')
                    if plane is not None:
                        normal,p=plane
                        # A marginal first floor can veto every later desk.
                        # Require clearance even within the plane fit tolerance.
                        floor_min = .85 + (PLANE_TOL if self.floor is None else 0)
                        if (self.eye-p)@normal*(1 if label==3 else -1)>(floor_min if label==3 else .55):
                            accepted=self.level(normal)
                            if label==3 and accepted and (self.floor is None or (p-self.floor)@self.up<.23):
                                self.floor=p
            self.desk(z)
            self.chair(depth)
            self.window()
            self.tracks={k:v for k,v in self.tracks.items() if self.tick-v['seen']<=MAX_TRACK_AGE}
        info=dict(generation=self.generation,anchors=self.active,
                  up=self.up.tolist() if self.up is not None else None,
                  floor=self.floor.tolist() if self.floor is not None else None)
        return info,self.mask
