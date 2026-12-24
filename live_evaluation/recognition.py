"""Layout-independent observation, local OCR and optional local VLM assistance.

The recognizers read visible labels only. They never assign hidden identities,
invent move history, or equate board orientation with the player's side.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import time
import unicodedata

from PIL import Image

from .contracts import BOARD_CONFIDENCE_THRESHOLD
from .geometry import BoardGeometry
from .local_http import encode_image, local_url, request_json
from .manual_override import (apply_manual_square_to_observation, index_square, manual_square_evidence,
                              square_index, validate_manual_label)
from .vision import BoardOrientationDetector, BoardOrientationDetection, ViewerDetector, ReadyDetector, LABELS


GLYPHS = {'车':'R','車':'R','俥':'R','伡':'R','马':'N','馬':'N','傌':'N','相':'B','象':'B',
          '仕':'A','士':'A','帅':'K','帥':'K','将':'K','將':'K',
          '炮':'C','砲':'C','兵':'P','卒':'P'}


def glyph_kind(text):
    # NFKC folds compatibility ideographs (e.g. 車 -> 車). OCR may split a
    # radical from 車/馬; reading the one actual piece character also handles
    # 亻車, 彳馬 and whitespace. Never alias lookalikes such as 倬/陣/碼.
    hits=[GLYPHS[c] for c in unicodedata.normalize('NFKC',str(text)) if c in GLYPHS]
    return hits[0] if len(hits)==1 else None


@dataclass(frozen=True)
class ScreenObservation:
    scene: str = 'unknown'
    geometry: BoardGeometry | None = None
    board: tuple[str, ...] = ('?',) * 90
    confidence: tuple[float, ...] = (0.0,) * 90
    viewer: str | None = None
    viewer_confidence: float = 0.0
    viewer_source: str = 'unknown'
    evidence: dict = field(default_factory=dict)
    reason: str = ''
    backend: str = 'local'

    def __post_init__(self):
        if self.scene not in {'board','ready','matching','finished','occluded','unknown'}:
            raise ValueError('Invalid scene')
        if len(self.board)!=90 or any(p not in LABELS|{'?'} for p in self.board):
            raise ValueError('Observation needs 90 visible square labels')
        if len(self.confidence)!=90 or any(not math.isfinite(c) or not 0<=c<=1 for c in self.confidence):
            raise ValueError('Invalid square confidence')
        if self.viewer not in {None,'w','b'} or not math.isfinite(self.viewer_confidence) or not 0<=self.viewer_confidence<=1:
            raise ValueError('Invalid viewer evidence')

    @property
    def complete(self):
        return self.scene=='board' and self.geometry is not None and '?' not in self.board and min(self.confidence)>=BOARD_CONFIDENCE_THRESHOLD

    @property
    def unread_squares(self):
        return tuple(chr(97+i%9)+str(i//9) for i,(label,score) in enumerate(zip(self.board,self.confidence))
                     if label=='?' or score<BOARD_CONFIDENCE_THRESHOLD)

    def diagnostics(self):
        return {'scene':self.scene,'backend':self.backend,'unknown_squares':self.board.count('?'),
                'unread_squares':list(self.unread_squares),
                'viewer':self.viewer,'viewer_confidence':self.viewer_confidence,
                'reason':self.reason,'geometry':self.geometry.to_dict() if self.geometry else None,
                'evidence':self.evidence}


def _fit_axis(values, count, radius, limit):
    import numpy as np
    points=np.asarray(values,dtype=float)
    best=None
    # Circle centres can be displaced by highlights/shadows; fit a whole lattice.
    candidates=set()
    for first in points:
        for second in points:
            delta=abs(first-second)
            for steps in range(1,count):
                spacing=delta/steps
                # Large, flat piece faces can nearly touch: lattice spacing
                # is then about two radii. Requiring a gap made localization
                # depend on incidental smaller glyph/highlight circles.
                if 1.8*radius<=spacing<=3.6*radius:candidates.add(round(spacing,1))
    for spacing in candidates:
        for point in points:
            for column in range(count):
                origin=point-column*spacing
                if origin<radius*.5 or origin+(count-1)*spacing>limit-radius*.5:continue
                indices=np.rint((points-origin)/spacing).astype(int)
                error=np.abs(points-(origin+indices*spacing))
                match=(indices>=0)&(indices<count)&(error<spacing*.09)
                coverage=len(set(indices[match]));hits=int(match.sum())
                if coverage<(6 if count==10 else 7) or hits<14:continue
                score=hits+coverage*2-float(np.minimum(error,spacing*.09)[match].sum())/spacing
                if best is None or score>best[0]:best=(score,origin,spacing,indices,match)
    if best is None:return None
    _,origin,spacing,indices,match=best
    for _ in range(3):
        error=np.abs(points-(origin+indices*spacing));good=match&(error<spacing*.07)
        if good.sum()<10:break
        fitted=np.polyfit(indices[good],points[good],1)
        spacing,origin=float(fitted[0]),float(fitted[1])
    return origin,spacing


def _fit_line_axis(values, count, limit, min_spacing):
    """Fit a nearly complete grid axis, including both visible outer lines."""
    import numpy as np
    points=np.asarray(values,dtype=float)
    if len(points)<count-1:return None
    best=None
    for first in points:
        for last in points:
            spacing=(last-first)/(count-1)
            if spacing<min_spacing:continue
            indices=np.rint((points-first)/spacing).astype(int)
            error=np.abs(points-(first+indices*spacing))
            good=(indices>=0)&(indices<count)&(error<spacing*.05)
            covered=set(indices[good])
            if len(covered)<count-1 or not {0,count-1}<=covered:continue
            score=(len(covered),int(good.sum()),-float(error[good].sum())/spacing)
            if best is None or score>best[0]:best=(score,indices,good)
    if best is None:return None
    _,indices,good=best
    clusters=[(i,float(np.median(points[good&(indices==i)]))) for i in sorted(set(indices[good]))]
    spacing,origin=np.polyfit([i for i,_ in clusters],[v for _,v in clusters],1)
    if origin<0 or origin+(count-1)*spacing>=limit:return None
    return float(origin),float(spacing)


class GridLocator:
    """Locate pieces or the full 9×10 line lattice, independent of client margins."""

    source='global_circles'

    def locate(self,image: Image.Image):
        import cv2
        import numpy as np
        self.source='global_circles'
        factor=min(950/max(image.size),max(1.0,650/min(image.size)))
        gray=cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2GRAY)
        if gray.std()<5:return None,()
        small=cv2.resize(gray,None,fx=factor,fy=factor)
        width,height=small.shape[1],small.shape[0]
        blurred=cv2.GaussianBlur(small,(5,5),1.2)
        rough=cv2.HoughCircles(blurred,cv2.HOUGH_GRADIENT,1.2,max(12,min(width,height)/20),
            param1=100,param2=38,minRadius=max(7,round(min(width,height)*.023)),
            maxRadius=max(10,round(min(width,height)*.065)))
        if rough is None or len(rough[0])<14:return self._locate_lines(image)
        hist={}
        for radius in rough[0,:,2]:
            key=round(float(radius)/3)*3;hist[key]=hist.get(key,0)+1
        best=None
        for radius in sorted(hist,key=hist.get,reverse=True)[:4]:
            circles=cv2.HoughCircles(blurred,cv2.HOUGH_GRADIENT,1.2,max(12,radius*1.65),
                param1=100,param2=40,minRadius=max(6,round(radius*.85)),maxRadius=round(radius*1.2))
            if circles is None or not 16<=len(circles[0])<=60:continue
            all_points=circles[0]
            points=all_points
            # A selected-square ring can be larger than actual pieces. Its
            # centre must not pull the fitted ranks toward a neighbouring row.
            median_radius=float(np.median(points[:,2]))
            points=points[(points[:,2]>=median_radius*.82)&(points[:,2]<=median_radius*1.12)]
            if len(points)<16:continue
            x=_fit_axis(points[:,0],9,radius,width);y=_fit_axis(points[:,1],10,radius,height)
            if x is None or y is None:continue
            if not .88<x[1]/y[1]<1.12:continue
            g=BoardGeometry(x[0]/factor,y[0]/factor,(x[0]+8*x[1])/factor,(y[0]+9*y[1])/factor)
            matched=[]
            residual=0.0
            for px,py,pr in all_points/factor:
                col=round((float(px)-g.left)/g.file_spacing);row=round((float(py)-g.top)/g.rank_spacing)
                if 0<=col<9 and 0<=row<10:
                    gx,gy=g.left+col*g.file_spacing,g.top+row*g.rank_spacing
                    if math.hypot(float(px)-gx,float(py)-gy)<g.file_spacing*.23:
                        matched.append((float(px),float(py),float(pr)))
                        residual+=math.hypot(float(px)-gx,float(py)-gy)/g.file_spacing
            score=len(matched)-residual*2
            if len(matched)>=20 and (best is None or score>best[0]):best=(score,g,tuple(matched))
        if best is not None:
            refined,circles=self.refine(image,best[1])
            if refined is not None:return refined,circles
        return self._locate_lines(image)

    def _locate_lines(self,image):
        """An endgame cannot supply twenty circles; require the visible grid instead."""
        import cv2
        import numpy as np
        factor=min(950/max(image.size),max(1.0,650/min(image.size)))
        gray=cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2GRAY)
        small=cv2.resize(gray,None,fx=factor,fy=factor)
        length=min(small.shape)*.25
        lines=cv2.HoughLinesP(cv2.Canny(small,40,120),1,np.pi/180,
            threshold=max(40,round(length*.45)),minLineLength=length,maxLineGap=12)
        if lines is None:return None,()
        vertical=[];horizontal=[]
        for x1,y1,x2,y2 in lines.reshape(-1,4):
            if abs(x2-x1)<=2 and abs(y2-y1)>=length:
                vertical.append(((float(x1)+float(x2))/2,min(y1,y2),max(y1,y2)))
            if abs(y2-y1)<=2 and abs(x2-x1)>=length:
                horizontal.append(((float(y1)+float(y2))/2,min(x1,x2),max(x1,x2)))
        x=_fit_line_axis([v[0] for v in vertical],9,small.shape[1],12*factor)
        y=_fit_line_axis([v[0] for v in horizontal],10,small.shape[0],12*factor)
        if x is None or y is None or not .88<x[1]/y[1]<1.12:return None,()
        # The two fitted axes must belong to the same rectangle. Long UI lines
        # outside it and a few surviving lines beneath a popup are insufficient.
        for segments,axis,count,cross,other_count in ((vertical,x,9,y,10),(horizontal,y,10,x,9)):
            supported=set();start=cross[0];end=start+(other_count-1)*cross[1]
            for value,first,last in segments:
                index=round((value-axis[0])/axis[1])
                overlap=max(0,min(last,end)-max(first,start))
                # Hough endpoints are integer pixels; tolerate their rounding.
                if (0<=index<count and abs(value-axis[0]-index*axis[1])<axis[1]*.06
                        and overlap+1>(end-start)*.28):supported.add(index)
            if len(supported)<count-1 or not {0,count-1}<=supported:return None,()
        g=BoardGeometry(x[0]/factor,y[0]/factor,(x[0]+8*x[1])/factor,(y[0]+9*y[1])/factor)
        circles,_=self._circles_on_grid(image,g)
        self.source='grid_lines'
        return g,tuple(circles)

    def _circles_on_grid(self,image,geometry):
        """Read occupancy independently of how many pieces remain on the board."""
        import cv2
        import numpy as np
        g=geometry;spacing=min(g.file_spacing,g.rank_spacing)
        points=[];cells=[]
        for row in range(10):
            for col in range(9):
                x=g.left+col*g.file_spacing;y=g.top+row*g.rank_spacing;r=spacing*.54
                left,top,right,bottom=round(x-r),round(y-r),round(x+r),round(y+r)
                patch=image.crop((left,top,right,bottom)).convert('RGB').resize((100,100),Image.Resampling.BICUBIC)
                gray=cv2.cvtColor(np.asarray(patch),cv2.COLOR_RGB2GRAY)
                circles=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1),cv2.HOUGH_GRADIENT,1.2,50,
                    param1=100,param2=22,minRadius=25,maxRadius=48)
                if circles is None:continue
                valid=[(float(px),float(py),float(pr)) for px,py,pr in circles.reshape(-1,3) if math.hypot(float(px)-50,float(py)-50)<18]
                if not valid:continue
                px,py,pr=min(valid,key=lambda p:math.hypot(p[0]-50,p[1]-50))
                points.append((left+px*(right-left)/100,top+py*(bottom-top)/100,pr*(right-left)/100));cells.append((col,row))
        return points,cells

    def refine(self,image,geometry):
        """Recheck every square at a common scale; global Hough misses small rims."""
        import numpy as np
        g=geometry;points,cells=self._circles_on_grid(image,g)
        if len(cells)<6 or len({c for c,r in cells})<3 or len({r for c,r in cells})<3:return None,()
        # Medians give each occupied file/rank equal weight despite a full back
        # rank and keep decorative/highlight rings from shifting the grid.
        axes=[]
        for axis,count in ((0,9),(1,10)):
            clusters=[(index,float(np.median([p[axis] for p,c in zip(points,cells) if c[axis]==index]))) for index in sorted({c[axis] for c in cells})]
            step,origin=np.polyfit([c for c,v in clusters],[v for c,v in clusters],1)
            axes.append((float(origin),float(step)))
        x,y=axes
        if not .85<x[1]/y[1]<1.15:return None,()
        refined=BoardGeometry(x[0],y[0],x[0]+8*x[1],y[0]+9*y[1],g.red_bottom)
        return refined,tuple(points)

    def validate(self,image,geometry):
        """Require current circular pieces on a proposed or previous lattice."""
        g=geometry;spacing=min(g.file_spacing,g.rank_spacing)
        if g.left<0 or g.top<0 or g.right>=image.width or g.bottom>=image.height:return None,()
        refined,circles=self.refine(image,g)
        if refined and max(abs(getattr(g,k)-getattr(refined,k)) for k in ('left','top','right','bottom'))<spacing*.15:
            return refined,circles
        detected,circles=self._locate_lines(image)
        if detected and max(abs(getattr(g,k)-getattr(detected,k)) for k in ('left','top','right','bottom'))<spacing*.15:
            return replace(detected,red_bottom=g.red_bottom),circles
        return None,()


class LocalRecognizer:
    def __init__(self,config=None):
        import cv2
        cv2.setNumThreads(2)
        config=config or {}
        self.ocr_url=local_url(config.get('ocr_url','http://127.0.0.1:8766'))
        self.vlm_url=local_url(config.get('vlm_url','http://127.0.0.1:8765'))
        self.model=config.get('model','Qwen3-VL-2B-Instruct')
        self.timeout=min(10,max(1,float(config.get('timeout_s',10))))
        self.locator=GridLocator();self.orientation=BoardOrientationDetector();self.viewer=ViewerDetector()
        self.ready=ReadyDetector();self._glyph_cache={};self._vlm_cache={}
        self._manual_square_cache: dict[str, str] = {}

    @classmethod
    def from_file(cls,path):
        path=Path(path)
        return cls(json.loads(path.read_text(encoding='utf-8')) if path.exists() else {})

    def reset_cache(self):
        self._glyph_cache.clear();self._vlm_cache.clear()
        self._manual_square_cache.clear()

    def fork(self):
        """A visual worker owns its caches; only checked results cross threads."""
        return LocalRecognizer({'ocr_url':self.ocr_url,'vlm_url':self.vlm_url,
                                'model':self.model,'timeout_s':self.timeout})

    @staticmethod
    def square_pixels(image,g,index):
        x,y=g.point(chr(97+index%9)+str(index//9))
        radius=min(g.file_spacing,g.rank_spacing)*.48
        crop=image.crop((round(x-radius),round(y-radius),round(x+radius),round(y+radius))).convert('RGB')
        return hashlib.sha256(str(crop.size).encode()+crop.tobytes()).hexdigest()

    def register_manual_square(self, image, observation: ScreenObservation, square: str,
                               label: str) -> tuple[ScreenObservation, str | None]:
        index = square_index(square)
        validate_manual_label(label)
        if observation is None or observation.scene != 'board' or observation.geometry is None:
            raise ValueError('Manual selection requires a board with geometry')
        pixel_hash = observation.evidence.get('square_pixels', {}).get(str(index))
        if not pixel_hash and image is not None:
            pixel_hash = self.square_pixels(image, observation.geometry, index)
        if pixel_hash:
            if len(self._manual_square_cache) > 200:
                self._manual_square_cache.clear()
            self._manual_square_cache[pixel_hash] = label
        updated = apply_manual_square_to_observation(observation, square, label, pixel_hash=pixel_hash)
        return updated, pixel_hash

    def merge_visual(self,image,current,visual):
        """Accept late glyphs only on the exact native pixels they described."""
        g=visual.geometry
        if g is None:return current
        hashes=visual.evidence.get('square_pixels',{})
        if current.geometry is None:
            if not hashes or any(hashes.get(str(i))!=self.square_pixels(image,g,i) for i in range(90)):
                return current
            return visual
        if current.geometry!=g:return current
        labels=list(current.board);scores=list(current.confidence);merged=[]
        resolutions=dict(current.evidence.get('glyph_resolutions',{}))
        for key,resolution in visual.evidence.get('glyph_resolutions',{}).items():
            i=int(key)
            if (labels[i]!='?' or visual.board[i]=='?' or visual.confidence[i]<BOARD_CONFIDENCE_THRESHOLD
                    or hashes.get(key)!=self.square_pixels(image,g,i)):continue
            labels[i]=visual.board[i];scores[i]=visual.confidence[i];merged.append(chr(97+i%9)+str(i//9))
            resolutions[key]=resolution
            x,y=g.point(chr(97+i%9)+str(i//9));radius=round(min(g.file_spacing,g.rank_spacing)*.28)
            crop=image.crop((x-radius,y-radius,x+radius,y+radius)).convert('RGB').resize((160,160),Image.Resampling.BICUBIC)
            self._glyph_cache[hashlib.sha256(crop.tobytes()).hexdigest()]={
                'text':resolution['glyph'],'confidence':scores[i],'source':resolution['source'],
                'alternatives':visual.evidence.get('glyph_readings',{}).get(key,{}).get('alternatives',[])}
        if not merged:return current
        return replace(current,board=tuple(labels),confidence=tuple(scores),backend=visual.backend,
            evidence={**current.evidence,'glyph_resolutions':resolutions,'visual_merged_squares':merged,
                      'visual_elapsed_ms':visual.evidence.get('vlm',{}).get('_elapsed_ms')})

    def _request_glyphs(self,patches,deadline):
        remaining=self.timeout if deadline is None else deadline-time.monotonic()
        if remaining<=0:raise RuntimeError('本轮字形识别等待预算已用尽')
        response=request_json(self.ocr_url,'/recognize',{'images':[encode_image(p) for p in patches]},
                              timeout=min(3,remaining))
        entries=response.get('entries',[])
        if len(entries)!=len(patches):raise ValueError('OCR result count mismatch')
        return entries

    def glyphs(self,patches,*,deadline=None):
        results=[None]*len(patches);missing=[];positions=[]
        for i,patch in enumerate(patches):
            key=hashlib.sha256(patch.tobytes()).hexdigest()
            if key in self._glyph_cache:results[i]=self._glyph_cache[key]
            else:
                # Chinese single-character recognition is sensitive to the
                # amount of wooden margin. Read two crops, preserving both
                # readings for independent VLM corroboration.
                missing.extend([patch,patch.crop((17,17,143,143)).resize((160,160),Image.Resampling.BICUBIC)])
                positions.append((i,key))
        if missing:
            entries=self._request_glyphs(missing,deadline)
            for n,(i,key) in enumerate(positions):
                alternatives=entries[n*2:n*2+2]
                valid=[entry for entry in alternatives if glyph_kind(entry.get('text','')) is not None]
                entry=dict(max(valid or alternatives,key=lambda e:float(e.get('confidence',0))))
                entry['alternatives']=alternatives
                results[i]=entry
            uncertain=[(i,key) for i,key in positions if not self._reliable_glyph(results[i])]
            if uncertain:
                # Wooden rims can look like additional strokes (兵 -> 宾).
                # Re-read the actual ink on white; never alias a mistaken OCR
                # word to a piece or infer its identity from board position.
                try:
                    entries=self._request_glyphs([self._ink_glyph(patches[i]) for i,_ in uncertain],deadline)
                    for (i,_),retry in zip(uncertain,entries):
                        alternatives=results[i]['alternatives']+[{**retry,'preprocessing':'ink_on_white'}]
                        valid=[e for e in alternatives if glyph_kind(e.get('text','')) is not None]
                        entry=dict(max(valid or alternatives,key=lambda e:float(e.get('confidence',0))))
                        entry['alternatives']=alternatives;results[i]=entry
                except (RuntimeError,ValueError) as error:
                    for i,_ in uncertain:results[i]['retry_error']=str(error)
            # An uncertain or non-piece reading must be retried on later frames.
            for i,key in positions:
                if self._reliable_glyph(results[i]):self._glyph_cache[key]=results[i]
        return results

    @staticmethod
    def _reliable_glyph(entry):
        return (glyph_kind(entry.get('text','')) is not None
                and float(entry.get('confidence',0))>=.90)

    @staticmethod
    def _ink_glyph(patch):
        import numpy as np
        from PIL import ImageOps
        # Preserve the inner 80% of the colour crop, excluding the circular rim.
        crop=patch.convert('RGB').resize((160,160),Image.Resampling.BICUBIC).crop((16,16,144,144))
        pixels=np.asarray(crop).astype(float)
        red=(pixels[:,:,0]-pixels[:,:,1]>45)&(pixels[:,:,0]-pixels[:,:,2]>60)&(pixels[:,:,1]<150)
        ink=red if red.sum()>crop.width*crop.height*.06 else pixels.max(2)<130
        mask=Image.fromarray(np.where(ink,0,255).astype('uint8')).convert('RGB')
        return ImageOps.expand(mask,border=12,fill='white').resize((160,160),Image.Resampling.BICUBIC)

    def observe(self,image: Image.Image, *, geometry=None, allow_vlm=True, need_viewer=True,
                previous=None, fixed_geometry=False):
        started=time.monotonic();deadline=started+self.timeout;detected,circles=None,()
        if geometry is not None:
            # Keep an anchor that still matches the current visible pieces.
            # Sparse positions can otherwise alias a global fit by whole files.
            detected,circles=self.locator.validate(image,geometry)
        anchored=detected is not None
        if anchored and fixed_geometry and max(abs(getattr(detected,k)-getattr(geometry,k))
                for k in ('left','top','right','bottom'))<=2:
            detected=geometry
        if detected is None:detected,circles=self.locator.locate(image)
        evidence={'elapsed_ms':0,'circle_count':len(circles),'need_viewer':need_viewer,
                  'layout_source':'validated_previous_layout' if anchored else self.locator.source}
        if detected is None:
            if self.ready.detect(image)>=.90:return ScreenObservation(scene='ready',reason='等待平台进入棋局',evidence=evidence)
            if allow_vlm:return self._vlm(image,ScreenObservation(reason='未找到完整棋盘',evidence=evidence),deadline)
            return ScreenObservation(reason='未找到完整棋盘；请移开遮挡或等待棋局显示',evidence=evidence)
        orientation=self.orientation.detect(image,detected)
        if orientation.red_bottom is None and geometry is None:
            orientation=self._read_king_orientation(image,detected,orientation,deadline)
        if orientation.red_bottom is None and geometry is not None:
            orientation=replace(orientation,red_bottom=geometry.red_bottom,confidence=.90,
                                evidence={'source':'validated_previous_layout'})
        if orientation.red_bottom is None:
            fallback=ScreenObservation(geometry=detected,reason='无法核对棋盘方向',evidence=evidence)
            return self._vlm(image,fallback,deadline) if allow_vlm else fallback
        g=replace(detected,red_bottom=orientation.red_bottom)
        evidence['image_size']=list(image.size)
        evidence['timing_ms']={'layout':round((time.monotonic()-started)*1000,1)}
        side=self.viewer.detect(image)
        evidence['viewer_detection']={'source':side.source,'confidence':side.confidence,'details':side.evidence}
        evidence['orientation']=orientation.evidence
        import numpy as np
        labels=['?']*90;confidence=[0.0]*90;patches=[];indices=[];colors={};glyph_readings={}
        spacing=min(g.file_spacing,g.rank_spacing)
        kings={}
        if orientation.evidence.get('source') in {'visible_home_king_glyphs','visible_palace_king_glyphs'}:
            # Template matching already read and localized both actual glyphs.
            # Keep that direct evidence when single-character OCR is weaker.
            for label,box in zip(orientation.evidence.get('labels',()),orientation.evidence.get('boxes',())):
                cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
                index=min(range(90),key=lambda i:math.dist((cx,cy),g.point(f'{chr(97+i%9)}{i//9}')))
                if math.dist((cx,cy),g.point(f'{chr(97+index%9)}{index//9}'))<spacing*.35:
                    kings[index]=label
        background=np.median(np.asarray(image.crop((g.left,g.top,g.right,g.bottom))),axis=(0,1))
        previous_ok=(previous is not None and previous.scene=='board' and previous.geometry==g
                     and previous.evidence.get('image_size')==list(image.size))
        fingerprints={};reused=[]
        for rank in range(10):
            for file in range(9):
                i=rank*9+file;x,y=g.point(f'{chr(97+file)}{rank}')
                key=str(i);fingerprints[key]=self.square_pixels(image,g,i)
                manual_label = self._manual_square_cache.get(fingerprints[key])
                if manual_label is not None:
                    labels[i] = manual_label
                    confidence[i] = 1.0
                    evidence.setdefault('manual_overrides', {})[key] = manual_square_evidence(
                        index_square(i), manual_label, fingerprints[key])
                    continue
                if i in kings:
                    labels[i]=kings[i];confidence[i]=orientation.confidence;continue
                if (previous_ok and previous.board[i]!='?' and previous.confidence[i]>=BOARD_CONFIDENCE_THRESHOLD
                        and previous.evidence.get('square_pixels',{}).get(key)==fingerprints[key]):
                    labels[i]=previous.board[i];confidence[i]=previous.confidence[i];reused.append(f'{chr(97+file)}{rank}')
                    if key in previous.evidence.get('glyph_readings',{}):
                        glyph_readings[key]=previous.evidence['glyph_readings'][key]
                    if key in previous.evidence.get('glyph_resolutions',{}):
                        evidence.setdefault('glyph_resolutions',{})[key]=previous.evidence['glyph_resolutions'][key]
                    continue
                column=file if g.red_bottom else 8-file
                row=9-rank if g.red_bottom else rank
                # Outer ranks and the riverbanks have T-shaped grid lines.
                edges=tuple(edge for edge,at_edge in (('left',column==0),('right',column==8),
                    ('top',row==0 or (row==5 and 0<column<8)),
                    ('bottom',row==9 or (row==4 and 0<column<8))) if at_edge)
                inner=round(spacing*.175)
                pixels=np.asarray(image.crop((x-inner,y-inner,x+inner,y+inner))).astype(float)
                radius=round(spacing*.28)
                patch=image.crop((x-radius,y-radius,x+radius,y+radius)).convert('RGB')
                a=np.asarray(patch).astype(float)
                occupied=any(math.hypot(cx-x,cy-y)<spacing*.24 for cx,cy,_ in circles)
                if not occupied:
                    empty=np.asarray(image.crop((x-spacing*.16,y-spacing*.16,x+spacing*.16,y+spacing*.16)))
                    # At the perimeter, the outside half contains the darker
                    # wooden frame. Compare only pixels inside the grid.
                    if column==0:empty=empty[:,empty.shape[1]//2:]
                    elif column==8:empty=empty[:,:empty.shape[1]//2]
                    if row==0:empty=empty[empty.shape[0]//2:]
                    elif row==9:empty=empty[:empty.shape[0]//2]
                    # Small white move rings are not piece-sized circles, but
                    # can brighten the sample enough to fail the colour check.
                    # Visible grid lines still establish that the square is empty.
                    if (float(np.abs(np.median(empty,axis=(0,1))-background).mean())<38
                            or self._empty_grid_cross(pixels,background,edges=edges)
                            or self._empty_grid_cross(a,background,edges=edges)):
                        labels[i]='.';confidence[i]=.94
                    continue
                red=(a[:,:,0]-a[:,:,1]>45)&(a[:,:,0]-a[:,:,2]>60)&(a[:,:,1]<150)
                is_red=int(red.sum())>max(20,patch.width*patch.height*.06)
                ink=((pixels[:,:,0]>pixels[:,:,1]*1.65)&(pixels[:,:,0]>pixels[:,:,2]*1.8)&(pixels[:,:,1]<115)) if is_red else (pixels.max(2)<110)
                # Flat brown covers satisfy the absolute red-ink thresholds.
                # A uniform centre has no glyph strokes, whatever its colour.
                flat_face=float(pixels.std(axis=(0,1)).max())<4
                if flat_face or ink.sum()<max(15,pixels.shape[0]*pixels.shape[1]*.035):
                    # A white halo or green legal-move dot can cover the centre
                    # completely. Check the actual grid just outside it too.
                    if (self._empty_grid_cross(pixels,background,edges=edges)
                            or self._empty_grid_cross(a,background,edges=edges)):
                        labels[i]='.';confidence[i]=.94;continue
                    if int((pixels.min(2)>230).sum())>=2:
                        # A bright move marker can temporarily hide the grid.
                        # Await the next frame instead of inventing a cover.
                        evidence.setdefault('transient_markers',[]).append(f'{chr(97+file)}{rank}')
                        continue
                    labels[i]='X' if is_red else 'x';confidence[i]=.94;continue
                if f'{chr(97+file)}{rank}' in ('e0','e9') and orientation.evidence.get('source') in {'visible_home_king_glyphs','visible_home_king_ocr'}:
                    labels[i]='K' if rank==0 else 'k';confidence[i]=orientation.confidence;continue
                # Colour crops retain stroke edges and are substantially more
                # readable to Paddle than a hard threshold of red on wood.
                canvas=patch.resize((160,160),Image.Resampling.BICUBIC)
                patches.append(canvas);indices.append(i);colors[i]=is_red
        ocr_started=time.monotonic()
        if patches:
            try:
                for i,entry in zip(indices,self.glyphs(patches,deadline=deadline)):
                    text=str(entry.get('text','')).strip();score=float(entry.get('confidence',0))
                    kind=glyph_kind(text)
                    glyph_readings[str(i)]={'text':text,'confidence':score,'red':colors[i],
                        'alternatives':entry.get('alternatives',[entry])}
                    if 'source' in entry:glyph_readings[str(i)]['source']=entry['source']
                    if 'retry_error' in entry:
                        evidence.setdefault('ocr_retry_errors',{})[str(i)]=entry['retry_error']
                    if kind is not None and score>=BOARD_CONFIDENCE_THRESHOLD:
                        labels[i]=kind if colors[i] else kind.lower();confidence[i]=score
            except (RuntimeError,ValueError) as error:evidence['ocr_error']=str(error)
        evidence['glyph_readings']=glyph_readings
        evidence['square_pixels']=fingerprints;evidence['reused_squares']=reused
        evidence['timing_ms']['ocr']=round((time.monotonic()-ocr_started)*1000,1)
        evidence['elapsed_ms']=round((time.monotonic()-started)*1000,1)
        observation=ScreenObservation(scene='board',geometry=g,board=tuple(labels),confidence=tuple(confidence),
            viewer=side.viewer,viewer_confidence=side.confidence,viewer_source=side.source,evidence=evidence,
            reason='等待确认我方红黑' if side.viewer is None else '')
        if allow_vlm and (not observation.complete or (need_viewer and observation.viewer is None)):
            return self._vlm(image,observation,deadline)
        return observation

    def _read_king_orientation(self,image,g,fallback,deadline=None):
        radius=round(min(g.file_spacing,g.rank_spacing)*.28);cx=(g.left+g.right)/2
        patches=[image.crop((round(cx)-radius,round(y)-radius,round(cx)+radius,round(y)+radius)).resize((160,160),Image.Resampling.BICUBIC) for y in (g.top,g.bottom)]
        try:
            readings=self.glyphs(patches,deadline=deadline);sides=[]
            for entry in readings:
                text=entry['text'];score=entry['confidence']
                side='w' if any(c in text for c in '帅帥') else 'b' if any(c in text for c in '将將') else None
                if side is None or score<.90:return fallback
                sides.append(side)
            if sides[0]==sides[1]:return fallback
            return BoardOrientationDetection(sides==['b','w'],min(e['confidence'] for e in readings),
                {'source':'visible_home_king_ocr','readings':readings})
        except (RuntimeError,ValueError):return fallback

    def _vlm(self,image,fallback,deadline=None):
        g=fallback.geometry
        readings=fallback.evidence.get('glyph_readings',{})
        missing={chr(97+int(i)%9)+str(int(i)//9):i for i in readings if fallback.board[int(i)]=='?'}
        # A board-only crop has no evidence of the player's side. Asking the
        # model to guess it adds both latency and false certainty.
        # Resolve visible glyphs first. Combining their crops with an unrelated
        # player/scene schema makes the small local model echo that schema.
        has_player_ui=not missing and fallback.viewer is None and fallback.evidence.get('need_viewer',True) and (g is None or g.top>image.height*.12 or image.height-g.bottom>image.height*.12)
        # A transient overlay with no readable glyph crop cannot be resolved
        # by this request. Keep it unknown and wait for the next frame.
        if g is not None and not missing and not has_player_ui:return fallback
        if fallback.complete and (fallback.viewer is not None or not has_player_ui):return fallback
        relevant=image if has_player_ui or g is None else image.crop((g.left,g.top,g.right,g.bottom))
        requested=dict(list(missing.items())[:4])
        scope={'glyphs':requested,'player_ui':has_player_ui}
        digest=hashlib.sha256(relevant.tobytes()+json.dumps(scope,sort_keys=True).encode()).hexdigest()
        cached=self._vlm_cache.get(digest)
        if cached is not None:
            if '_error' not in cached:return self._apply_vlm(image,fallback,cached,requested,allow_viewer=has_player_ui)
            if time.monotonic()<cached['_retry_at']:
                return replace(fallback,evidence={**fallback.evidence,'vlm_error':cached['_error']})
        prompt=('Read this Jieqi (covered Xiangqi) game screenshot. Return ONLY a JSON object. '
            'scene: board/ready/matching/finished/occluded/unknown; '
            'viewer: w (our player red), b (our player black), or null. '
            'Read OUR side ONLY from explicit player/avatar markers, never infer from board orientation. '
            'viewer_evidence: a short string describing the visible marker; '
            'viewer_box: [left,top,right,bottom] normalized 0..1 bounding the explicit OUR-side marker, or null. '
            'red_bottom: true/false/null; geometry: [left,top,right,bottom] normalized 0..1 at first/last grid intersections, or null. '
            'glyphs: object mapping the requested square names to their actual visible Chinese character, or null. '
            'Do not invent history or covered-piece identities. Unknown fields must be null. '
            +('There are NO player markers in this board crop; viewer MUST be null. ' if not has_player_ui else '')
            +'Requested visible glyph squares: '+json.dumps(list(missing)))
        if not has_player_ui and missing:
            prompt=('Read the visible Xiangqi piece character in each named crop. '
                'The allowed actual glyphs are: '+' '.join(GLYPHS)+'. '
                '俥/伡 (亻車) are rook variants; 傌 (亻馬) is a horse variant. '
                'Return ONLY JSON '+json.dumps({'glyphs':{s:None for s in list(missing)[:4]}})
                +'. Replace null with the actual visible character if clear; otherwise keep null. '
                'Do not infer from board coordinates or moves. Never guess covered identities.')
        parts=[{'type':'text','text':prompt}]
        if has_player_ui or not missing:parts.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+encode_image(image)}})
        if g is not None:
            for square in list(missing)[:4]:
                x,y=g.point(square);radius=min(g.file_spacing,g.rank_spacing)*.35
                crop=image.crop((x-radius,y-radius,x+radius,y+radius)).resize((160,160))
                parts.extend([{'type':'text','text':'Visible glyph at '+square},
                    {'type':'image_url','image_url':{'url':'data:image/png;base64,'+encode_image(crop)}}])
        try:
            result=request_json(self.vlm_url,'/v1/chat/completions',{'model':self.model,'max_tokens':250,
                'messages':[{'role':'user','content':parts}]},timeout=max(.1,min(self.timeout,deadline-time.monotonic())) if deadline else self.timeout)
            raw=result['choices'][0]['message']['content'];start=raw.find('{');end=raw.rfind('}')
            payload=json.loads(raw[start:end+1])
            if not isinstance(payload,dict):raise ValueError('Vision result must be an object')
            if payload.get('glyphs') is not None and not isinstance(payload['glyphs'],dict):raise ValueError('Invalid glyph result')
            payload['_elapsed_ms']=result.get('elapsed_ms')
            if len(self._vlm_cache)>100:self._vlm_cache.clear()
            self._vlm_cache[digest]=payload
            return self._apply_vlm(image,fallback,payload,requested,allow_viewer=has_player_ui)
        except (RuntimeError,ValueError,KeyError,TypeError) as error:
            if len(self._vlm_cache)>100:self._vlm_cache.clear()
            self._vlm_cache[digest]={'_error':str(error),'_retry_at':time.monotonic()+5}
            return replace(fallback,evidence={**fallback.evidence,'vlm_error':str(error)},
                reason=fallback.reason or '本地视觉服务未就绪；可确认红黑后继续')

    def _apply_vlm(self,image,fallback,payload,missing,*,allow_viewer=False):
        evidence={**fallback.evidence,'vlm':payload}
        labels=list(fallback.board);confidence=list(fallback.confidence)
        # The requested crop is direct visual evidence even when OCR reads a
        # non-piece word. Keep credible conflicting OCR unresolved, and record
        # a lower acceptance score when VLM supplies the only valid reading.
        # Rules legality never participates in selecting the glyph identity.
        resolutions=dict(evidence.get('glyph_resolutions',{}))
        for square,glyph in (payload.get('glyphs') or {}).items():
            if square not in missing or not isinstance(glyph,str):continue
            index=int(missing[square]);ocr=fallback.evidence['glyph_readings'][str(index)]
            kind=glyph_kind(glyph)
            if kind is None:continue
            alternatives=ocr.get('alternatives') or [ocr]
            agreeing=any(glyph_kind(alt.get('text',''))==kind and float(alt.get('confidence',0))>=.35
                         for alt in alternatives)
            conflicting=any(glyph_kind(alt.get('text','')) not in (None,kind)
                            and float(alt.get('confidence',0))>=BOARD_CONFIDENCE_THRESHOLD for alt in alternatives)
            if not conflicting:
                score=.90 if agreeing else .75
                source='vlm+ocr' if agreeing else 'vlm_only'
                labels[index]=kind if ocr['red'] else kind.lower();confidence[index]=score
                resolutions[str(index)]={'source':source,'glyph':glyph,'kind':kind,'confidence':score}
                # Reuse only the exact crop's visual reading during the fresh
                # check; do not promote a VLM-only reading to high-confidence
                # OCR. Changing pixels or resetting recognition drops the hit.
                if fallback.geometry:
                    x,y=fallback.geometry.point(square);r=round(min(fallback.geometry.file_spacing,fallback.geometry.rank_spacing)*.28)
                    crop=image.crop((x-r,y-r,x+r,y+r)).convert('RGB').resize((160,160),Image.Resampling.BICUBIC)
                    key=hashlib.sha256(crop.tobytes()).hexdigest()
                    self._glyph_cache[key]={'text':glyph,'confidence':score,'source':source,'alternatives':alternatives}
        if resolutions:evidence['glyph_resolutions']=resolutions
        result=replace(fallback,board=tuple(labels),confidence=tuple(confidence),evidence=evidence,backend='local+paddleocr+qwen3vl')
        box=payload.get('viewer_box');viewer=payload.get('viewer');note=payload.get('viewer_evidence')
        try:
            marker=self.normalized_geometry(box,image,marker=True)
            g=fallback.geometry
            outside=g is None or marker.bottom<g.top or marker.top>g.bottom or marker.right<g.left or marker.left>g.right
            if allow_viewer and viewer in {'w','b'} and outside and isinstance(note,str) and len(note)>2:
                result=replace(result,viewer=viewer,viewer_confidence=.90,viewer_source='local_vlm_marker',reason='')
        except (ValueError,TypeError):pass
        if fallback.geometry is None:
            scene=payload.get('scene','unknown')
            try:
                proposed=self.normalized_geometry(payload.get('geometry'),image)
                if type(payload.get('red_bottom')) is not bool:raise ValueError('No orientation')
                proposed=replace(proposed,red_bottom=payload['red_bottom'])
                validated,_=self.locator.validate(image,proposed)
                if validated is not None:
                    # Re-read all labels locally on the validated lattice.
                    reread=self.observe(image,geometry=validated,allow_vlm=False)
                    return replace(reread,viewer=result.viewer,viewer_confidence=result.viewer_confidence,
                                   viewer_source=result.viewer_source,evidence={**reread.evidence,'vlm':payload})
            except (ValueError,TypeError):pass
            if scene in {'ready','matching','finished','occluded','unknown'}:
                result=replace(result,scene=scene,reason='等待棋局清晰显示')
        return result

    @staticmethod
    def _empty_grid_cross(pixels,background,*,edges=()):
        """A selection ring may surround an empty, still-visible grid crossing."""
        import numpy as np
        median=np.median(pixels,axis=(0,1))
        if float(np.abs(median-background).mean())>=38:return False
        distance=np.linalg.norm(pixels-median,axis=2);h,w=distance.shape
        # Some highlighted intersections use paired lines around a hollow
        # centre. Include both strokes before measuring ink in the corners.
        band=max(1,round(min(h,w)*.2))
        rows=slice(h//2-band,h//2+band+1);cols=slice(w//2-band,w//2+band+1)
        vertical=distance[:,cols].max(1)>25
        horizontal=distance[rows,:].max(0)>25
        # At an outer intersection the grid stops at the centre, forming a
        # T or corner. Require lines only toward the board's interior. This
        # context comes from the visible lattice, independent of move rules.
        if 'top' in edges:vertical=vertical[h//2:]
        elif 'bottom' in edges:vertical=vertical[:h//2+1]
        if 'left' in edges:horizontal=horizontal[w//2:]
        elif 'right' in edges:horizontal=horizontal[:w//2+1]
        away=np.ones((h,w),dtype=bool);away[rows,:]=False;away[:,cols]=False
        corner_ink=distance>25
        if int((pixels.min(2)>230).sum())>=2:
            # White rings and their halo are overlays, not dark grid ink.
            # Still require actual dark lines in both axes: a blank wooden
            # covered face under a white marker must remain occupied/unknown.
            dark=pixels.mean(2)<min(float(median.mean()),float(background.mean()))-20
            if dark[:,cols].max(1).sum()<2 or dark[rows,:].max(0).sum()<2:return False
            corner_ink=dark
        vertical_threshold=.65 if 'top' in edges or 'bottom' in edges else .8
        return float(vertical.mean())>vertical_threshold and float(horizontal.mean())>.5 and float(corner_ink[away].mean())<.25

    @staticmethod
    def normalized_geometry(values,image,marker=False):
        if not isinstance(values,list) or len(values)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in values):
            raise ValueError('Invalid normalized geometry')
        left,top,right,bottom=values
        g=BoardGeometry(left*image.width,top*image.height,right*image.width,bottom*image.height)
        if not marker and (min(g.file_spacing,g.rank_spacing)<12 or not .85<g.file_spacing/g.rank_spacing<1.15):
            raise ValueError('Invalid board lattice proportions')
        return g
