"""Recheck the printed numerals and unit before transferring a circular scale."""
from pathlib import Path

import cv2
import numpy as np

from .fast_match import DescriptorBank
from .sector_ray import sweep_round


def patch_score(template, query, box):
    x1,y1,x2,y2 = box
    if x1<4 or y1<4 or x2+4>query.shape[1] or y2+4>query.shape[0]:
        return 0.
    source = template[y1:y2,x1:x2]
    region = query[y1-4:y2+4,x1-4:x2+4]
    if source.std()<6 or region.std()<5:
        return 0.
    return float(cv2.matchTemplate(region,source,cv2.TM_CCOEFF_NORMED).max())


class PrintedRoundScale:
    def __init__(self, path):
        with np.load(Path(path),allow_pickle=False) as data:
            self.data = {k:data[k] for k in data.files}
        self.sift = cv2.SIFT_create(nfeatures=450)
        self.bank = DescriptorBank(self.data['desc'],self.data['owners'])

    def calibrations(self, image):
        """Yield verified fixed print and its reference-to-frame transform."""
        size = 360
        data = self.data
        gray = cv2.cvtColor(cv2.resize(image,(size,size),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        keypoints, desc = self.sift.detectAndCompute(gray,None)
        if desc is None or len(desc)<12:
            return
        query_points = np.float32([p.pt for p in keypoints])
        counts = self.bank.vote_owners(desc,len(data['units']),k=3,use_top=3,dist_thresh=245.0,unique_per_query=True)
        for idx in np.argsort(counts)[-4:][::-1]:
            if counts[idx]<12:
                continue
            li,ti,_ = self.bank.owner_to_query_knn2_ratio(idx,desc,0.75)
            if len(li)<12:
                continue
            g_pos = self.bank.owner_global_idx[int(idx)]
            src = data['xy'][g_pos[li]]
            dst = query_points[ti]
            matrix,inliers = cv2.findHomography(src,dst,cv2.RANSAC,2.7)
            if matrix is None or inliers.sum()<12 or inliers.mean()<.52:
                continue
            if cv2.contourArea(cv2.convexHull(src[inliers.ravel().astype(bool)]))<.08*size**2:
                continue
            aligned = cv2.warpPerspective(gray,matrix,(size,size),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            valid = np.isfinite(data['values'][idx])
            values = data['values'][idx][valid]
            glyphs = data['labels'][idx][valid]
            source = data['patches'][idx]
            score = [patch_score(source,aligned,(x-17,y-13,x+18,y+14)) for x,y in np.rint(glyphs).astype(int)]
            unit_score = patch_score(source,aligned,data['unit_boxes'][idx])
            if np.median(score)<.53 or sum(s>.53 for s in score)<3 or unit_score<.40:
                continue
            ticks = data['ticks'][idx][valid]
            pivot = data['pivots'][idx]
            point = lambda xy: cv2.perspectiveTransform(np.float32(xy)[None],matrix)[0]/size
            anchors = np.column_stack((values,point(ticks)))
            center = point([pivot])[0]
            if np.any(anchors[:,1:]<-.015) or np.any(anchors[:,1:]>1.015):
                continue
            quality = np.median(score)*unit_score**.44*np.sqrt(inliers.sum())
            yield dict(quality=quality,index=int(idx),transform=matrix,anchors=anchors,center=center,
                       unit=str(data['units'][idx]),support=int(inliers.sum()),unit_correlation=unit_score,
                       numeral_correlation=float(np.median(score)))

    def read(self, image):
        candidates = []
        for match in self.calibrations(image):
            anchors, center = match['anchors'], match['center']
            signal = sweep_round(image,anchors,center)
            if signal is not None:
                candidates.append((match['quality'],dict(value=signal['value'],unit=match['unit'],pivot=center.tolist(),
                        tip=signal['tip'],ticks=anchors[:,0].tolist(),support=match['support'],
                        unit_correlation=match['unit_correlation'],numeral_correlation=match['numeral_correlation'],
                        line_signal=signal['line_signal'])))
        if not candidates:
            return None
        candidates.sort(key=lambda c:-c[0])
        best = candidates[0][1]
        for quality,other in candidates[1:]:
            if quality<.68*candidates[0][0]:
                break
            if (other['unit']!=best['unit'] or other['ticks']!=best['ticks'] or
                    abs(other['value']-best['value'])>.025*np.ptp(best['ticks'])):
                return None
        return best
