"""Online object anchors. Metres, RGB, registered depth in mm and camera-to-world poses.
No calibration or scene state is read from disk. One active instance per family.
"""
import cv2
import numpy as np

PLANE_TOL = .027
KINDS = ('desk', 'chair', 'window', 'cup')
CLASSES = {'desk': [33, 15], 'chair': [19, 30, 75, 31],
           'window': [8, 63, 18], 'cup': [98, 147, 135]}
LUT = {}
for key, values in CLASSES.items():
    LUT[key] = np.isin(np.arange(256), values).astype('B')
PROTECTED = np.isin(np.arange(256), [12,17,19,30,31,36,41,67,74,75,89,98,125,135,143,147]).astype('B')


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-8)


def robust_center(points):
    """Trim radial outliers without relying on the choice of world axes."""
    center=points.mean(axis=0)
    d2=np.sum((points-center)**2,axis=1)
    scale=max(float(np.median(d2))*4.,1e-7)
    weights=1./(1.+d2/scale)
    return center+np.sum((points-center)*weights[:,None],axis=0)/weights.sum()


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
        self.rng = np.random.default_rng(37)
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

    def surface(self, mask, horizontal, tol=PLANE_TOL, *, floor=False):
        # Throttle SVD/RANSAC input independently of camera resolution.
        sub = mask[::2,::2] & self.valid[::2,::2]
        points = self.xyz[::2,::2][sub]
        cold = floor and not self.gravity_samples and len(points) >= .2 * sub.size
        return fit(points, self.up, horizontal, self.rng, tol, cold_floor=cold)

    def track(self, kind, center, right, up, dims, mask, confidence):
        if not np.isfinite(center).all() or min(dims) <= 0 or mask.sum()<8:
            return
        prev = self.tracks.get(kind)
        dist = dict(desk=.58, window=.75, chair=.38, cup=.055)[kind]
        matched = (prev and self.tick-prev['seen'] <= 9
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
            gain = .18 if kind!='cup' else .32
            if kind=='window':
                gain=.48 if mask.sum()>prev['area']*1.15 else .13
                if mask.sum()<prev['area']*.73:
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
                     seen=self.tick, hits=hits, area=int(mask.sum()),
                     first=prev['first'] if matched else self.seq)
        self.tracks[kind]=entry
        if hits < (3 if kind=='cup' else 2):
            return
        y,x = np.nonzero(mask)
        box = [2*int(x.min()),2*int(y.min()),2*int(x.max()+1),2*int(y.max()+1)]
        self.active[kind] = {k:entry[k].round(6).tolist() for k in ('center','right','up','size')}
        self.active[kind].update(first=entry['first'],hits=hits,box=box,
                                 confidence=round(float(min(.99,confidence*min(1.,.6+.1*hits))),3))
        self.mask[mask] = KINDS.index(kind)+1
        return entry

    def desk(self):
        # Support counts were tuned on 320-column semantic grids. Scale
        # isotropically for smaller images, keeping physical size gates fixed.
        candidate = self.groups['desk']
        area = min(1., (candidate.shape[1]/320)**2)
        if candidate.sum()<650*area:
            return
        plane = self.surface(candidate,True,.023)
        if plane is None:
            return
        up, point = plane
        if not .10 < (self.eye-point)@up < 1.35:
            return
        if not self.level(up):
            return
        height = (point-self.floor)@up if self.floor is not None else .74
        if not .50 < height < 1.07:
            return
        signed = cv2.transform(self.xyz, up[None])-point@up
        support = candidate & (abs(signed)<.032)&self.valid
        if support.sum()<530*area:
            return
        # Find one physically connected patch, excluding the laptop/keyboard.
        merged = cv2.morphologyEx(support.astype('B'),cv2.MORPH_CLOSE,np.ones((11,11),'B'))
        for part,_ in components(merged,600*area,2):
            solid = part&support
            pts = self.xyz[solid][::4]
            if len(pts)<105*area:
                continue
            r = unit(np.cross(up,self.eye-point))
            f = np.cross(r,up)
            xy = (pts-point)@np.stack((r,f),1)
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
            center=point+r*x+f*y
            right=(r*np.cos(theta)+f*np.sin(theta)).astype('f')
            # Match the dominant tabletop colour. Preserve dark edges, other
            # objects, and labels whose colour disagrees with the support.
            colour=np.median(self.rgb[solid][::12],axis=0)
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
            keep &= cv2.LUT(self.ids,PROTECTED)==0
            if keep.sum()<320*area:
                continue
            obj=self.track('desk',center,right,up,[w,height,d],keep,.92)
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
                self.cup(signed,solid,up,right)
            return

    def table_edge(self,keep,signed,point,up,height):
        # A rectangle around an L-shaped pair of desks spans empty space. Fit a
        # measured dropping edge and extend the model only behind that edge.
        support=dilate(keep,11)&(abs(signed)<.039)&self.valid
        drop=(signed<-.085)|~self.valid
        edge=support&dilate(drop,9)
        edge[:4]=edge[-4:]=False
        edge[:,:4]=edge[:,-4:]=False
        pts=self.xyz[edge]
        if len(pts)>600:
            pts=pts[::len(pts)//600+1]
        found=None
        if len(pts)>35:
            a,b=pts[self.rng.integers(len(pts),size=(2,65))]
            ns=np.cross(b-a,up)
            ns/=np.maximum(np.linalg.norm(ns,axis=1,keepdims=True),1e-6)
            ns[(ns*(self.eye-a)).sum(1)<0]*=-1
            scores=abs(np.einsum('ij,kj->ik',ns,pts)-(ns*a).sum(1)[:,None])<.024
            scores[np.linalg.norm(b-a,axis=1)<.19]=False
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
                p=self.xyz[keep][::8]-middle
                z=p[abs(p@right)<(hi-lo)*.5]@front
                if len(z)<32 or (z<-.055).mean()<.42:
                    continue
                d=np.clip(-np.percentile(z,3),.36,.92)
                center=middle-front*d*.5
                dims=np.float32([hi-lo+.04,height,d])
                found=(center,right,dims)
                break
        prev=self.table
        if found:
            center,right,dims=found
            if prev and self.tick-prev[3]<7 and np.linalg.norm(center-prev[0])<.35 and right@prev[1]>.94:
                center=.65*prev[0]+.35*center
                right=unit(.75*prev[1]+.25*right)
                dims=.7*prev[2]+.3*dims
            self.table=(center,right,dims,self.tick)
        elif not prev or self.tick-prev[3]>3 or np.linalg.norm(prev[0]-point)>.8:
            return
        center,right,dims,_=self.table
        right=unit(right-up*(right@up))
        self.active['desk']['model']=dict(center=center.tolist(),right=right.tolist(),
                                          up=up.tolist(),size=dims.tolist())

    def cup(self, signed, desk, up, right):
        # A compact object protruding above, and supported by, the worktop.
        zone=dilate(desk,83)&self.valid
        elevated=zone&(signed>.035)&(signed<.215)
        r,g,b=cv2.split(self.rgb)
        blue=(cv2.subtract(b,r)>26)&(cv2.subtract(b,g)>14)&(r<115)
        evidence=self.groups['cup']|blue
        candidates=[]
        for blob,(x,y,w,h,area) in components(cv2.morphologyEx(
                elevated.astype('B'),cv2.MORPH_OPEN,np.ones((3,3),'B')),20,28):
            if w>52 or h>70 or w<4 or h<5 or h<.66*w:
                continue
            points=self.xyz[blob]
            heights=signed[blob]
            high=np.percentile(heights,94)
            if not .077<high<.197 or heights.min()>.078:
                continue
            base=points-heights[:,None]*up
            med=robust_center(base)
            err=np.linalg.norm(base-med,axis=1)
            rad=np.percentile(err,86)
            if not .012<rad<.068 or high<rad*1.85:
                continue
            if np.count_nonzero(evidence&blob)<max(7,area*.105):
                continue
            # A partial depth return at the bottom of a tall bottle can
            # resemble a short cup. Look above it for a continuing silhouette.
            above=self.groups['cup'][max(0,y-h):y,x:x+w]
            if above.size and np.count_nonzero(above)>.30*w*h:
                continue
            if (heights>high*.51).mean()<.41:
                continue
            # Reject flat patches or truncated tops of larger items.
            if (zone&(signed>=.215)&dilate(blob,7)).sum()>area*.12:
                continue
            front=unit(self.eye-med-up*((self.eye-med)@up))
            center=med-front*.016
            # Refine the contact with the centre of the measured label.
            label=blue&dilate(blob,9)&zone&(signed>.027)&(signed<.18)
            if label.sum()>12 and label.sum()<area*1.6:
                mark=robust_center(self.xyz[label])
                mark-=up*((mark-med)@up)
                center=mark-front*.026
            elif np.count_nonzero(self.groups['cup']&blob)<area*.34:
                continue
            projected=(center-self.eye)@self.rot
            if projected[2]<=0:
                continue
            fx,fy,cx,cy=self.intr[:4]
            i,j=np.rint((projected[:2]/projected[2]*[fx,fy]+[cx,cy])/2).astype(int)
            local=desk[max(0,j-12):j+13,max(0,i-12):i+13]
            if local.sum()<18:
                continue
            # Keep the foot on the observed local desk patch. Slightly
            # different levels occur on adjacent desks fitted as one plane.
            dz=signed[max(0,j-12):j+13,max(0,i-12):i+13][local]
            center+=up*np.median(dz)
            score=area+2*np.count_nonzero(blue&blob)
            candidates.append((score,center,blob,float(high),float(rad)))
        if candidates:
            _,base,blob,h,r=max(candidates,key=lambda c:c[0])
            width=np.clip(2*r+.012,.069,.098)
            self.track('cup',base,right,up,[width,h+.008,width],dilate(blob,3),.79)

    def chair(self):
        chair=self.groups['chair']
        if chair.sum()<850:
            return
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
            plane=self.surface(comp,False,.045)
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
            if support.sum()<area*.17:
                continue
            pts=self.xyz[support][::3]-point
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
                    levels=self.xyz[table][::9]@up
                    if np.count_nonzero(abs(levels-seat@up)<.105)>.33*len(levels):
                        continue
            if self.floor is None and np.count_nonzero(comp&(self.ids==75))<180 and area<4000:
                continue
            pts=self.xyz-seat
            seat_patch=(abs(cv2.transform(pts,up[None]))<.105)&(offset>.075)&(offset<.64)
            seat_pixels=np.count_nonzero(seat_patch&comp&self.valid)
            if seat_pixels<115 and (self.floor is None or (comp&(self.ids==75)).sum()<400):
                continue
            inside=comp&self.valid&(abs(offset)<.075)
            tone=np.median(self.gray[inside][::6])
            cushion=comp&self.valid&(abs(cv2.transform(pts,right[None]))<max(.245,width*.60))
            cushion&=inside|seat_patch
            cushion&=abs(self.gray.astype('f')-tone)<max(44,tone*.58)
            if cushion.sum()<500:
                continue
            obj=self.track('chair',seat,right,up,[max(.41,width),height,.46],cushion,.87)
            if obj is not None:
                foot=(obj['center']-self.floor)@obj['up'] if self.floor is not None else .46
                self.active['chair']['seatHeight']=float(np.clip(foot,.32,.61))
            return

    def window(self):
        win=self.groups['window']
        if win.sum()<1050:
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
            plane=self.surface(ring,False,.045)
            if plane is None:
                continue
            normal,point=plane
            if normal@(self.eye-point)<0:
                normal=-normal
            right=unit(np.cross(self.up,normal))
            up=np.cross(normal,right)
            den=self.dirs[opening][::5]@normal
            if np.percentile(den,90)>-.28:
                continue
            hits=self.eye+self.dirs[opening][::5]*(((point-self.eye)@normal)/den)[:,None]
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
            self.xyz=self.eye+self.dirs*z.astype('f')[:,:,None]
            for label in (3,5):
                if np.count_nonzero(ids==label)>700:
                    plane=self.surface(ids==label,True,floor=label==3)
                    if plane is not None:
                        normal,p=plane
                        # A marginal first floor can veto every later desk.
                        # Require clearance even within the plane fit tolerance.
                        floor_min = .85 + (PLANE_TOL if self.floor is None else 0)
                        if (self.eye-p)@normal*(1 if label==3 else -1)>(floor_min if label==3 else .55):
                            accepted=self.level(normal)
                            if label==3 and accepted and (self.floor is None or (p-self.floor)@self.up<.23):
                                self.floor=p
            self.desk()
            self.chair()
            self.window()
            self.tracks={k:v for k,v in self.tracks.items() if self.tick-v['seen']<=9}
        info=dict(generation=self.generation,anchors=self.active,
                  up=self.up.tolist() if self.up is not None else None,
                  floor=self.floor.tolist() if self.floor is not None else None)
        return info,self.mask

