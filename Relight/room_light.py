"""World-space diffuse IBL, window shadows and dielectric GGX for the TUM scene."""
from pathlib import Path
import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class RoomLight:
    def __init__(self, device):
        here = Path(__file__).parent
        planes = json.loads((here/'out/room_shell.json').read_text())
        self.shell = [(p['kind'], p['axis'], torch.tensor(p['plane'], device=device))
                      for p in planes]
        with np.load(here / 'out/room_lighting.npz') as data:
            for field in ('start','axes','env','light'):
                setattr(self, field, torch.as_tensor(data[field], device=device, dtype=torch.float32))
            self.grid = torch.from_numpy(data['grid']).to(device).float()[None]
            size = torch.tensor(self.grid.shape[2:], device=device)
            self.factor = 2 / ((size - 1) * float(data['cell']))
        self.maps = []
        for name in ('brick', 'wood'):
            raw = np.fromfile(here / f'tex_{name}.png', np.uint8)
            img = cv2.imdecode(raw, 1)[:,:,::-1].copy()
            self.maps.append((torch.from_numpy(img).to(device).float()/255).pow(2.2).permute(2,0,1)[None])

    def shade(self, rgb, depth, rays, pose, semantics, power):
        camera = torch.as_tensor(pose, device=rgb.device)
        direction = rays @ camera[:3,:3].T
        world = camera[:3,3] + direction * depth
        coord = ((world - self.start) * self.factor - 1).flip(-1)
        info = F.grid_sample(self.grid, coord[None,None], align_corners=True)[0,:,0].permute(1,2,0)
        normal = info[:,:,:3]
        support = (normal.norm(dim=-1,keepdim=True)*2).clamp(0,1)
        normal = F.normalize(normal, dim=-1)
        ao, visibility, wall, floor, ceiling = info[:,:,3:].split(1,-1)
        ao = torch.lerp(torch.ones_like(ao), ao, support)
        local_n = normal @ self.axes.T
        def sample(texture, uv):
            uv = uv.remainder(1) * 2 - 1
            return F.grid_sample(texture, uv[None], padding_mode='border',
                                 align_corners=False)[0].permute(1,2,0)
        albedo = rgb.pow(2.2)
        replaced = torch.zeros_like(wall)
        if semantics is not None:
            # Ray/plane intersection fixes the UV frame even where splat depth is noisy.
            for kind, axis, plane in self.shell:
                denom = direction @ plane[:3]
                offset = -(camera[:3,3] @ plane[:3] + plane[3])
                t = offset / torch.where(denom.abs()>.08, denom, torch.ones_like(denom))
                gap = (depth[:,:,0]-t).abs() * denom.abs()
                valid = (denom.abs()>.18) & (t>.1)
                prob = semantics[:,:,kind-1]
                mask = ((prob-.31)*2.6).clamp(0,1) * valid * ((.64-gap)*5).clamp(0,1)
                if kind == 1:
                    # Protect dark frames and the glazed section above the sill.
                    mask *= ((rgb.mean(-1)-.22)*8).clamp(0,1)
                    if axis == 2 and plane[3] < 0:
                        warm = (rgb[:,:,0]-rgb[:,:,2]).clamp_min(0)
                        mask *= ((.15-warm)*14).clamp(0,1)
                        mask *= ((.98-rgb.mean(-1))*14).clamp(0,1)
                mask = F.avg_pool2d(mask[None,None],7,1,3,count_include_pad=False)[0,0]
                mask = mask[...,None]*(1-replaced)
                local = (camera[:3,3]+direction*t[...,None]) @ self.axes.T
                if kind == 1:
                    tile = sample(self.maps[0],local[:,:,[2 if axis==0 else 0,1]]/1.65)
                    color = .26*tile+.52*tile.mean(-1,keepdim=True)+.055
                elif kind == 2:
                    wood = sample(self.maps[1],local[:,:,[0,2]]/1.95)
                    color = .55*wood+.29*wood.mean(-1,keepdim=True)
                    floor = torch.maximum(floor,mask)
                else:
                    color = torch.full_like(rgb,.76)
                color = F.avg_pool2d(color.permute(2,0,1),5,1,2,count_include_pad=False).permute(1,2,0)
                albedo = torch.lerp(albedo,color,mask)
                replaced += mask
                normal = torch.lerp(normal, -plane[:3]*denom.sign()[...,None],mask)
            normal = F.normalize(normal,dim=-1)
            local_n = normal @ self.axes.T
        view = F.normalize(-direction, dim=-1)
        light = self.light-world
        distance2 = light.square().sum(-1,keepdim=True)
        light = F.normalize(light,dim=-1)
        half = F.normalize(view+light, dim=-1)
        def dot(a,b):
            return (a*b).sum(-1,keepdim=True).clamp(0,1)
        nl, nv, nh, vh = dot(normal,light), dot(normal,view), dot(normal,half), dot(view,half)
        roughness = .86-.46*floor
        a2 = roughness.pow(4)
        distribution = a2 / (torch.pi * (nh.square()*(a2-1)+1).square())
        k = (roughness+1).square()/8
        fresnel = .04 + .96*(1-vh).pow(5)
        specular = distribution*fresnel / (4*(nv*(1-k)+k)*(nl*(1-k)+k))
        irradiance = torch.cat([local_n,-local_n],-1).relu().square() @ self.env
        indirect = (.42+.41*irradiance)*(.58+.42*ao)
        window = power*visibility*nl*5/(distance2+3)
        radiance = albedo*indirect + (albedo*.96+torch.pi*specular)*window
        lit = radiance.clamp(0,1).pow(1/2.2)
        # Existing highlights and shading are already present in photographic objects.
        return torch.lerp(rgb, lit, torch.maximum(support*.30, replaced))
