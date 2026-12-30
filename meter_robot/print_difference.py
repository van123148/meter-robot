"""Measure a moving shaft against a registered background of fixed graduations."""
import cv2
import numpy as np
from pathlib import Path

from .electrical_registration import features, normalized, patch_score
from .fast_match import DescriptorBank
from .sector_ticks import graduated_arc
from .shaft_strip import ShaftStrip


def ridge(gray):
    gray = gray.astype(np.float32)
    return np.maximum(0, cv2.GaussianBlur(gray, (0, 0), 3.6) - gray)


class PrintDifference:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.d = {key: data[key] for key in data.files}
        self.sift = cv2.SIFT_create(nfeatures=1150, contrastThreshold=.014)
        self.indices={str(key):index for index,key in enumerate(self.d['keys'])}
        self.matcher=None
        self.bank=DescriptorBank(self.d['desc'],self.d['owner'])
        self.strip=ShaftStrip(Path(path).with_name('registered_shaft_strip.torchscript'))

    def register(self, image):
        h, w = image.shape[:2]
        scale = min(1.6, 830 / max(w, h))
        size = tuple(max(1, round(n * scale)) for n in (w, h))
        gray = normalized(image, size)
        xy, desc = features(gray, self.sift)
        if desc is None or len(desc) < 14:
            return []
        grouped = self.bank.bank_to_query_knn2_ratio(desc, 0.78)
        hits = []
        ranked_owners = sorted(grouped.items(), key=lambda kv: -len(kv[1][0]))[:18]
        for index, (g_idx, _, t_idx, dists) in ranked_owners:
            if len(g_idx) < 11:
                break
            order = np.argsort(dists)
            unique_g = []; unique_t = []; seen_t = set()
            for k in order:
                ti = int(t_idx[k])
                if ti not in seen_t:
                    seen_t.add(ti)
                    unique_g.append(int(g_idx[k]))
                    unique_t.append(ti)
            if len(unique_g) < 11:
                continue
            src = self.d['xy'][unique_g]
            dst = xy[unique_t]
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.2, maxIters=600)
            if H is None or mask.sum() < 10:
                continue
            hull = cv2.convexHull(src[mask.ravel().astype(bool)])
            if cv2.contourArea(hull) < 6600:
                continue
            corners = np.float32([[[0, 0], [399, 0], [399, 399], [0, 399]]])
            bounds = cv2.perspectiveTransform(corners, H)[0]
            if not np.isfinite(bounds).all() or not cv2.isContourConvex(bounds):
                continue
            sides = np.linalg.norm(bounds - np.roll(bounds, 1, axis=0), axis=1)
            area = cv2.contourArea(bounds, oriented=True)
            if min(sides) < 37 or max(sides) > 7*min(sides) or not 1800 < area < 6 * gray.size:
                continue
            valid = np.isfinite(self.d['values'][index])
            marks = self.d['marks'][index][valid]
            projected = cv2.perspectiveTransform(marks[None], H)[0]
            visible = np.all((projected > 1) & (projected < np.array(size)-2), axis=1)
            if visible.sum() < 3:
                continue
            view = cv2.warpPerspective(gray, H, (400, 400), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            reference = self.d['print'][index]
            unit = patch_score(reference, view, self.d['unit_box'][index], 6)
            labels = self.d['numerals'][index][valid]
            label_xy = np.where(np.isfinite(labels), labels, marks)
            agreements = [patch_score(reference, view, [*(p-[16,14]), *(p+[16,14])], 5)
                          for p in label_xy[visible]]
            ink = float(np.median(agreements))
            scale_only = mask.sum()>=17 and ink>.69 and sum(n>.62 for n in agreements)>=3 and max(agreements[-2:])>.69
            if (unit < .52 and not scale_only) or ink < .61 or sum(n > .54 for n in agreements) < 3:
                continue
            native = np.diag([w/size[0], h/size[1], 1]) @ H
            hits.append(dict(index=index, H=native, view=view, inliers=int(mask.sum()),
                             ink=ink, unit_score=unit, rank=float(mask.sum())*ink*max(unit,.52),
                             bounds=bounds/size))
        return sorted(hits, key=lambda h: -h['rank'])

    def measure(self, hit):
        i = hit['index']
        valid = np.isfinite(self.d['values'][i])
        marks, values = self.d['marks'][i][valid].copy(), self.d['values'][i][valid]
        for j,(px,py) in enumerate(np.rint(marks).astype(int)):
            if not 25<px<375 or not 25<py<375:
                continue
            template=self.d['print'][i,py-13:py+14,px-13:px+14]
            nearby=hit['view'][py-18:py+19,px-18:px+19]
            _,corr,_,xy=cv2.minMaxLoc(cv2.matchTemplate(nearby,template,cv2.TM_CCOEFF_NORMED))
            if corr>.73:
                marks[j]+=np.asarray(xy)-5
        span = np.linalg.norm(marks[-1]-marks[0])
        curve = graduated_arc(marks, 64).astype('f')
        scale = np.interp(np.arange(len(curve))/64, np.arange(len(values)), values)
        center = self.d['pivot'][i]
        axis = center - curve
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1)
        normal = np.column_stack([-axis[:, 1], axis[:, 0]])
        current = ridge(hit['view'])
        static = self.d['background'][i].astype('f')
        support = self.d['coverage'][i]
        movable = np.maximum(0, current - .90*static)
        depth = np.linspace(.045, .36, 32, dtype=np.float32)[:, None, None] * span
        best = None
        near_best=None
        observed=hit['view'].astype('f')
        for slope in np.linspace(-.33,.33,15):
            positions = curve + depth*(axis + slope*normal)
            x, y = positions[:,:,0].astype('f'), positions[:,:,1].astype('f')
            trace = cv2.remap(movable, x, y, cv2.INTER_LINEAR)
            seen = cv2.remap(support, x, y, cv2.INTER_NEAREST) > 0
            # Unreliable background and permanently dark type cannot support or veto the shaft.
            static_trace = cv2.remap(static, x, y, cv2.INTER_LINEAR)
            seen &= static_trace < 27
            saturated = np.where(seen, np.minimum(trace, 74), 0)
            chunks = np.array([v.sum(0)/np.maximum(s.sum(0), 3)
                               for v,s in zip(np.array_split(saturated,4), np.array_split(seen,4))])
            scores = .50*np.mean(chunks,axis=0) + .50*np.sort(chunks,axis=0)[1]
            scores[seen.sum(axis=0)<13] = 0
            index = int(np.argmax(scores))
            if best is None:
                profile = scores.copy()
            else:
                profile = np.maximum(profile, scores)
            if best is None or scores[index] > best[0]:
                best = (float(scores[index]), index, positions[24,index].copy())
            # A thin shaft can be visible only between the graduated band and
            # the bezel. Test continuity in this short strip against both flanks;
            # a long counter edge elsewhere in the photo cannot supply this vote.
            near_pos=positions[:17]
            perp=normal-slope*axis
            def flank(offset):
                xy=(near_pos+np.float32(offset)*perp).astype('f')
                return cv2.remap(observed,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR)
            core=flank(0)
            transverse=np.maximum(np.minimum(flank(-2.4),flank(2.4)),
                                  np.minimum(flank(-4.7),flank(4.7)))-core
            short=np.clip(transverse-.36*static_trace[:17],-6,55)
            short=np.where(seen[:17],short,0)
            parts=np.stack([np.mean(z,axis=0) for z in np.array_split(short,3)])
            near=.48*np.median(parts,axis=0)+.32*np.min(parts,axis=0)+.20*np.mean(parts,axis=0)
            near[seen[:17].sum(axis=0)<8]=0
            k=int(near.argmax())
            near_profile=near.copy() if near_best is None else np.maximum(near_profile,near)
            if near_best is None or near[k]>near_best[0]:
                near_best=(float(near[k]),k,positions[15,k].copy())
        strength, index, inside = best
        other = np.abs(scale-scale[index]) > .048*np.ptp(values)
        runner_up = float(np.max(profile[other], initial=0))
        short,where,base=near_best
        rival=float(np.max(near_profile[abs(scale-scale[where])>.048*np.ptp(values)],initial=0))
        near_ratio=short/max(1,rival)
        same=abs(scale[index]-scale[where])<=.025*np.ptp(values) and short>=4.2 and near_ratio>=1.12
        return dict(value=float(scale[index]), tip=curve[index], base=inside, strength=strength,
                    ratio=strength/max(1,runner_up), span=[float(values[0]),float(values[-1])],
                    near_value=float(scale[where]),near_tip=curve[where],near_base=base,
                    near_ratio=near_ratio,near_strength=short,short_trace_agrees=bool(same))

    def deep_hits(self,image,prior,matcher):
        if 'nn_desc' in self.d and self.matcher is None:
            import torch
            from copy import copy
            if not isinstance(getattr(matcher,'net',None),torch.nn.Module):
                return []
            self.matcher=copy(matcher)
            self.matcher.data=self.d
            self.matcher.refs=self.d['print']
            self.matcher.points=self.d['nn_xy']
            self.matcher.bank=torch.from_numpy(self.d.pop('nn_desc')).to(device=matcher.device,dtype=torch.float32)
        if self.matcher is not None:matcher=self.matcher
        height,width=image.shape[:2]
        boxes=[[0,0,width,height]]
        box=prior.get('bbox') or (prior.get('classification') or {}).get('bbox')
        if box is not None:
            roi=np.clip(np.rint(np.array(box)*[width,height,width,height]),0,[width,height,width,height]).astype(int)
            dims=roi[2:]-roi[:2]
            if min(dims)>56 and np.prod(dims)<.86*width*height:
                boxes.append(roi)
        options=[]
        for m in matcher.match(image,prior,regions=boxes,allow_missing_unit=True)[:9]:
            i=self.indices.get(str(matcher.data['keys'][m['i']]))
            if i is None or m['n']<14 or m['ink']<.54 or (m['unit']<.43 and m['ink']<.66):
                continue
            H=np.asarray(m['H'])
            raw=cv2.warpPerspective(image,H,(400,400),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            gray=cv2.createCLAHE(2.,(6,6)).apply(cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY))
            box=cv2.perspectiveTransform(np.float32([[[0,0],[399,0],[399,399],[0,399]]]),H)[0]/[width,height]
            options.append(dict(index=i,H=H,view=gray,inliers=m['n'],ink=m['ink'],unit_score=m['unit'],
                                rank=m['n']*max(.50,m['unit'])*m['ink'],bounds=box))
        return options

    def review(self,image,prior,matcher=None):
        if (prior.get('unit') not in (None,'V','kV','mV','A','mA','µA') or prior.get('channels')
            or prior.get('scale_selection_uncertain') or prior.get('active_terminal') or prior.get('multiplier',1)!=1
            or (prior.get('kind')!='pointer' and prior.get('value') is not None)):
            return prior
        if np.max(np.ptp(image[::8,::8],axis=(0,1)))<2:
            return prior
        hits=self.register(image)
        if matcher is not None:
            hits+=self.deep_hits(image,prior,matcher)
        optical=self.select(image,prior,hits)
        return self.strip.resolve(image,self.d,prior,optical,hits)

    def select(self,image,prior,hits):
        if not hits:return prior
        hits=sorted(hits,key=lambda h:-h['rank'])
        top=hits[0]
        if any(np.linalg.norm(z['bounds'].mean(0)-top['bounds'].mean(0))>.18 for z in hits[1:] if z['rank']>.40*top['rank']):
            return prior
        options=[]
        used=set()
        known=prior.get('unit')
        unit_only=prior
        if known is None and prior.get('value') is not None:
            labels={}
            for hit in hits:
                i=hit['index'];vals=self.d['values'][i];vals=vals[np.isfinite(vals)]
                if (hit['unit_score']>=.68 and hit['ink']>=.65 and hit['inliers']>=18
                    and min(vals)<=prior['value']<=max(vals)):
                    labels.setdefault(str(self.d['units'][i]),{})[i]=hit
            if len(labels)==1:
                unit,proof=next(iter(labels.items()))
                if len(proof)>=2 or any(z['unit_score']>=.82 and z['inliers']>=32 for z in proof.values()):
                    unit_only=dict(prior,unit=unit,unit_source='registered_live_print')
        for hit in hits:
            i=hit['index'];unit=str(self.d['units'][i])
            if i in used or known not in (None,unit) or hit['rank']<.15*top['rank']:
                continue
            scale_only=(unit=='mA' and hit['inliers']>=20 and hit['ink']>=.67)
            if hit['ink']<.57 or (hit['unit_score']<.48 and not scale_only) or hit['inliers']<14:
                continue
            if not np.isfinite(self.d['pivot'][i]).all() or not self.d['coverage'][i].any():
                continue
            used.add(i)
            s=self.measure(hit)
            hit['shaft_measurement']=s
            if s['strength']>=5 and (s['ratio']>=1.20 or s['short_trace_agrees']):
                options.append((hit,s))
            if s['near_strength']>=5.2 and s['near_ratio']>=1.38 and not s['short_trace_agrees']:
                options.append((hit,dict(s,value=s['near_value'],tip=s['near_tip'],base=s['near_base'],
                                         strength=s['near_strength'],ratio=s['near_ratio'],near_only=True)))
            if len(used)>=6:break
        if not options:return unit_only
        def weight(hs):
            h,s=hs
            return h['ink']*max(.48,h['unit_score'])*min(1.4,h['inliers']/27)*min(3.,s['ratio'])*min(1.5,s['strength']/16)
        groups=[]
        for hit,s in options:
            unit=self.d['units'][hit['index']];span=np.ptp(s['span'])
            neighbors=[(h,m) for h,m in options if self.d['units'][h['index']]==unit
                       and m['span']==s['span'] and abs(m['value']-s['value'])<=.027*span]
            distinct={}
            for n in sorted(neighbors,key=weight,reverse=True):
                distinct.setdefault(n[0]['index'],n)
            neighbors=list(distinct.values())
            groups.append((sum(weight(n) for n in neighbors),neighbors))
        score,neighbors=max(groups,key=lambda g:g[0])
        top,measurement=max(neighbors,key=weight)
        span=np.ptp(measurement['span']);unit=str(self.d['units'][top['index']])
        value=float(np.average([s['value'] for _,s in neighbors],weights=[weight(n) for n in neighbors]))
        if any(g>.82*score and abs(ns[0][1]['value']-value)>.06*span for g,ns in groups):
            return unit_only
        previous=prior.get('value');multiple=len(neighbors)>=2
        line_support=measurement['short_trace_agrees']
        strong=(top['inliers']>=20 and top['ink']>=.67 and (top['unit_score']>=.56 or multiple and top['ink']>=.72)
                and ((measurement['ratio']>=1.58 and measurement['strength']>=10)
                     or line_support and measurement['strength']>=7 and measurement['ratio']>=1.26))
        shaft_agreement=False
        if strong and unit!='mA':
            from .electrical_registration import band_shaft
            i=top['index'];valid=np.isfinite(self.d['values'][i])
            view=cv2.warpPerspective(image,top['H'],(400,400),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            ridge_line=band_shaft(view,self.d['marks'][i,valid],self.d['values'][i,valid],self.d['pivot'][i])
            shaft_agreement=bool(ridge_line and abs(ridge_line['value']-value)<.026*span and ridge_line['line_signal']>15)
        corroborated=multiple or shaft_agreement
        limits=prior.get('observed_scale_interval') or []
        if unit!='mA' and len(limits)==2 and limits[0]==0 and (
            max(limits)>measurement['span'][1]*1.20 or max(limits)<measurement['span'][1]*.80):
            return unit_only
        if previous is not None:
            gap=abs(value-previous)/span
            # A short scan along the local print can peak on the adjacent
            # engraved division. Respect the agreement of a segmented shaft
            # and an independent strip reader for a small displacement.
            pair=prior.get('optical_estimates') or []
            if (gap < .082 and len(pair)==2 and abs(pair[0]-pair[1]) < .022*span
                    and prior.get('agreeing_prints',0)>=3 and prior.get('shaft_score',0)>.87
                    and prior.get('crossing_support',0)>.70
                    and prior.get('supporting_registration_inliers',0)>=40 and not shaft_agreement):
                return unit_only
            # Nearby optical estimates share registration error. Refining a strong
            # full reading within that uncertainty usually only moves the last digit.
            if gap<=.038:
                if not known and top['unit_score']>=.62 and (multiple or strong):
                    return dict(prior,unit=unit,unit_source='registered_live_print')
                return unit_only
            if (not corroborated and prior.get('read_path') in ('learned_graduation_crossing','segmented_registered_graduations')):
                return unit_only
            if not corroborated and (not strong or gap>.055):return unit_only
            if gap>.075 and not (corroborated and strong):return unit_only
            if gap<.055:
                value=.68*value+.32*previous
        elif not strong and not (multiple and top['inliers']>=18) and not (
                line_support and top['ink']>.76 and top['inliers']>=30 and measurement['ratio']>1.28):
            return prior
        measurement=dict(measurement,value=value)
        h,w = image.shape[:2]
        line = cv2.perspectiveTransform(np.float32([[measurement['base'],measurement['tip']]]),top['H'])[0]
        bounds = np.clip(top['bounds'],0,1)
        return dict(kind='pointer',status='candidate',value=measurement['value'],
                    unit=unit if known==unit or max(h['unit_score'] for h,_ in neighbors)>=.55 else None,
                    read_path='registered_moving_shaft',
                    bbox=[*bounds.min(0).tolist(),*bounds.max(0).tolist()],
                    pivot_xy_normalized=(line[0]/[w,h]).tolist(), tip_xy_normalized=(line[1]/[w,h]).tolist(),
                    pivot_kind='visible_needle_base',observed_scale_interval=measurement['span'],
                    shaft_contrast=round(measurement['strength'],2),peak_ratio=round(measurement['ratio'],2),
                    print_inliers=top['inliers'],corroborating_views=len(neighbors),independent_edge_agreement=shaft_agreement,
                    near_arc_agreement=line_support,
                    print_ink=round(top['ink'],3),unit_match=round(top['unit_score'],3),
                    estimate_only=True,acceptance_passed=False,alarm=None)
