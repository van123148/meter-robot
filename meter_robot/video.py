"""Headless video reader. Live sources use a one-frame mailbox."""
from collections import deque
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .alarm import evaluate_threshold
from .measurement_units import needs_review
from .station_frame import StationFrame, decision
from .visualize import PREVIEW_UNITS as PREVIEW_UNITS, render_annotated


def publish_image(out, frame):
    ok, encoded = cv2.imencode('.jpg', frame)
    if not ok:
        raise RuntimeError('Cannot encode preview')
    tmp = out/'annotated.tmp'
    tmp.write_bytes(encoded.tobytes())
    os.replace(tmp, out/'annotated.jpg')


def frames(source, replay):
    network = '://' in source
    cap = (cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                             cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000]) if network else
           cv2.VideoCapture(int(source) if source.isdigit() else source))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Cannot open video source')
    if replay:
        try:
            index = 0
            fps = cap.get(cv2.CAP_PROP_FPS)
            interval = 1/fps if 0 < fps <= 240 else 0
            while True:
                started = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    if index == 0:
                        raise RuntimeError('Video has no decodable frames')
                    return
                index += 1
                yield index, time.monotonic(), frame
                time.sleep(max(0., interval - (time.monotonic()-started)))
        finally:
            cap.release()
    else:
        mailbox = queue.Queue(maxsize=1)
        stop = threading.Event()

        def offer(item):
            try:
                mailbox.get_nowait()
            except queue.Empty:
                pass
            mailbox.put_nowait(item)

        def capture():
            try:
                index = 0
                while not stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    index += 1
                    offer((index, time.monotonic(), frame))
            finally:
                cap.release()
                offer(None)

        worker = threading.Thread(target=capture, daemon=True)
        worker.start()
        try:
            while True:
                try:
                    sample = mailbox.get(timeout=5)
                except queue.Empty:
                    raise RuntimeError('No fresh frame for 5 seconds') from None
                if sample is None:
                    raise RuntimeError('Video source disconnected')
                yield sample
        finally:
            stop.set()
            worker.join(timeout=.2)


def target_signature(frame, box):
    h,w=frame.shape[:2]
    bounds=np.asarray(box if box is not None else (0,0,1,1),dtype=float)
    if bounds.shape!=(4,) or not np.isfinite(bounds).all():return None
    bounds=bounds.clip(0,1)
    x,y,r,b=np.rint(bounds*[w,h,w,h]).astype(int)
    if r<=x or b<=y:return None
    thumb=cv2.resize(frame[y:b,x:r],(32,32),interpolation=cv2.INTER_AREA)
    return bounds,cv2.cvtColor(thumb,cv2.COLOR_BGR2GRAY).astype(np.float32)


def same_target(first,current):
    a,old=first
    b,new=current
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    union=(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter
    if inter<=0 or inter/union<.4:return False
    old=old-old.mean()
    new=new-new.mean()
    magnitude=float(np.linalg.norm(old)*np.linalg.norm(new))
    return magnitude>0 and float((old*new).sum())/magnitude>=.6


class StreamConsensus:
    """Require the requested number of consecutive fresh views of the same face."""
    def __init__(self, needed, *, assume_configured_unit=False, configured_unit=None, max_frame_gap_s=2.0):
        self.samples = deque(maxlen=needed)
        self.assume_configured_unit = bool(assume_configured_unit)
        self.configured_unit = configured_unit
        self.max_frame_gap_s = max_frame_gap_s

    def update(self,result,frame,received,fresh,replay):
        if needs_review(result) or result.get('scene_incomplete'):
            self.samples.clear()
            return 0,None,None
        text=result.get('text')
        value=result.get('value')
        state=result.get('state')
        kind=result.get('kind')
        instrument=result.get('instrument_type')
        unit=result.get('unit')

        # State-only industrial devices (indicator lights, switches, substation knife switches)
        if kind in ('indicator','switch','knife_switch'):
            signature=target_signature(frame,result.get('bbox')) if fresh and state else None
            if signature is None or result.get('status')!='candidate' or not isinstance(state,str) or not state:
                self.samples.clear()
                return 0,None,None
            if (self.samples and not replay and self.max_frame_gap_s is not None
                    and received-self.samples[-1][-1] > self.max_frame_gap_s):
                self.samples.clear()
            for previous in self.samples:
                k,subtype,u,t,scale,v,tol,image_sig,_=previous
                if (k,subtype,t)!=(kind,instrument,state) or not same_target(image_sig,signature):
                    self.samples.clear()
                    break
            self.samples.append((kind,instrument,None,state,None,None,0.,signature,received))
            if len(self.samples)<self.samples.maxlen:return len(self.samples),None,None
            reading=dict(kind=kind,state=state,value=None,unit=None)
            if instrument:
                reading['instrument_type']=instrument
            return len(self.samples),state,reading

        signature=target_signature(frame,result.get('bbox')) if fresh and value is not None else None
        interval=result.get('observed_scale_interval')
        tolerance=0.
        registered_range=None
        if kind=='linear':
            tolerance=.1
        elif kind=='oil_level':
            tolerance=2.5
        elif kind=='double_pointer' and isinstance(value,(int,float)):
            tolerance=max(.05,.02*abs(float(value)))
        if kind=='pointer' and interval and len(interval)==2:
            tolerance=.02*abs(float(interval[1])-float(interval[0]))
            path=result.get('read_path') or ''
            if path.startswith('registered_') or path in ('traced_sector_print_and_stroke','verified_round_print'):
                registered_range=tuple(interval)
        numeric_kinds=('pointer','linear','oil_level','double_pointer')
        if (signature is None or result.get('status')!='candidate' or
                not isinstance(value,(int,float)) or not math.isfinite(value) or
                (kind in ('pointer','linear','oil_level') and not unit) or
                (kind not in numeric_kinds and not text)):
            self.samples.clear()
            return 0,None,None
        if (self.samples and not replay and self.max_frame_gap_s is not None
                and received-self.samples[-1][-1] > self.max_frame_gap_s):
            self.samples.clear()
        for previous in self.samples:
            k,subtype,u,t,scale,v,tol,image_sig,_=previous
            if (v is None or (k,subtype,u,t,scale)!=(kind,instrument,unit,text,registered_range)
                    or abs(value-v)>min(tolerance,tol)+1e-9
                    or not same_target(image_sig,signature)):
                self.samples.clear()
                break
        self.samples.append((kind,instrument,unit,text,registered_range,value,tolerance,signature,received))
        if len(self.samples)<self.samples.maxlen:return len(self.samples),None,None
        if unit:
            reading=dict(kind=kind,value=value,unit=unit)
        elif self.assume_configured_unit and kind not in ('pointer','linear','oil_level') and (text or kind=='double_pointer'):
            reading=dict(kind=kind,value=value,unit=self.configured_unit,
                         unit_assumed=True,unit_source='configured_station')
        else:
            reading=None
        if reading and instrument:
            reading['instrument_type']=instrument
        if reading and state:
            reading['state']=state
        if reading and text:
            reading['text']=text
            if result.get('normalized_text') is not None:
                reading['normalized_text']=result['normalized_text']
        return len(self.samples),text,reading


def invalidate_stale(row):
    """Invalidate nested readings, not just the headline of a delayed frame."""
    row.update(status='stale', value=None, text=None, alarm=None, acceptance_passed=False)
    if 'state' in row:
        row['state'] = None
    for key in ('normalized_text', 'digit_string', 'printed_value', 'value_bounds',
                'threshold_check', 'confirmed', 'confirmed_value', 'optical_value',
                'printed_magnitude', 'deflection'):
        row.pop(key, None)
    if 'measurements' in row:
        row['measurements'] = []
    for key in ('stable_text', 'repeatable_reading'):
        if key in row:
            row[key] = None
    if 'consecutive' in row:
        row['consecutive'] = 0
    row.pop('secondary_value', None)
    for key in ('channels', 'instruments', 'auxiliary_regions', 'unresolved_windows', 'pointers'):
        for child in row.get(key) or ():
            if isinstance(child, dict):
                invalidate_stale(child)


def run_video(source, reader, out, cfg, *, kind=None):
    replay = '://' not in source and not source.isdigit() and Path(source).is_file()
    needed = max(1, int(cfg.get('confirm_frames', 3)))
    burst_mode = bool(cfg.get('burst_mode', False))
    burst_frames = max(needed, int(cfg.get('burst_frames', max(needed, 5)))) if burst_mode else None
    raw_stale = cfg.get('stale_timeout_s', None if burst_mode else 2.0)
    stale_timeout = None if raw_stale is None else float(raw_stale)
    live_budget = cfg.get('time_budget_s')
    if live_budget is None and not replay and not burst_mode and stale_timeout is not None:
        live_budget = max(0.5, stale_timeout - 0.35)
    view = StationFrame(cfg)
    max_gap = None if burst_mode or stale_timeout is None else max(2.0, stale_timeout * 1.5)
    consensus = StreamConsensus(
        needed,
        assume_configured_unit=bool(cfg.get('assume_configured_unit', False)),
        configured_unit=cfg.get('unit'),
        max_frame_gap_s=max_gap,
    )
    blank = np.zeros((280, 720, 3), np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    def message(label):
        frame = blank.copy()
        cv2.putText(frame, label, (15, 120), cv2.FONT_HERSHEY_SIMPLEX, .85, (245,245,245), 2)
        publish_image(out, frame)

    def log(data):
        data.update(timestamp=time.time(), asset_id=cfg['asset_id'])
        if cfg.get('station_id'):
            data['station_id'] = cfg['station_id']
        with (out/'events.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(data, ensure_ascii=False)+'\n')
        print(json.dumps(data, ensure_ascii=False), flush=True)

    message('Opening video...')
    mode_label = 'burst' if burst_mode else ('replay' if replay else 'live')
    log(dict(event='stream_start', mode=mode_label, burst_mode=burst_mode, roi_bbox=cfg.get('roi_bbox')))
    stream = frames(source, replay)
    reason = 'end_of_file'
    processed = 0
    visit_start = time.monotonic()
    review = None
    review_job = None
    try:
        for index, received, frame in stream:
            processed += 1
            start = time.monotonic()
            captured_at = time.time() - (start - received)
            result = view.read(reader, frame, kind, budget=live_budget)
            elapsed = time.monotonic()
            fresh = replay or stale_timeout is None or (elapsed - received <= stale_timeout)
            count,stable,reading=consensus.update(result,frame,received,fresh,replay)
            result.update(event='frame', frame=index, stable_text=stable, consecutive=count,
                          repeatable_reading=reading, alarm=None, acceptance_passed=False,
                          captured_at=captured_at, visit_ms=round((elapsed-visit_start)*1000,1),
                          inference_ms=round((elapsed-start)*1000,1),
                          local_frame_age_ms=round((elapsed-received)*1000,1))
            timed_out = decision(result) == 'timeout'
            if not fresh:
                invalidate_stale(result)
            result['decision'] = decision(result)
            if cfg.get('enable_alarm'):
                tc = evaluate_threshold(result, cfg, confirmed=(reading is not None))
                result['threshold_check'] = tc
                result['alarm'] = tc['alarm']
            log(result)
            preview = render_annotated(frame, result, cfg=cfg)
            publish_image(out, preview)
            if burst_mode:
                if reading is not None:
                    reason = 'burst_confirmed'
                    break
                if cfg.get('defer_review') and (timed_out or result['decision'] in ('pending','review','unreadable')):
                    # Retain at most one usable view. Do not pay for a second reader in the live process.
                    review = (frame, result)
                    if timed_out and cfg.get('engine') == 'auto':
                        reason = 'deferred_timeout'
                        break
                if processed >= burst_frames:
                    reason = 'burst_limit_reached'
                    break
        if review is not None and reason != 'burst_confirmed':
            from .deferred_review import enqueue
            review_job = enqueue(out, cfg, *review)
    except KeyboardInterrupt:
        reason = 'stopped'
    except Exception as exc:
        reason = 'stream_error'
        log(dict(event='error', message=str(exc), stable_text=None, repeatable_reading=None))
        raise
    finally:
        stream.close()
        if not processed or not burst_mode or reason in ('stream_error','stopped'):
            message(reason)
        log(dict(event='stream_end', reason=reason, review_job=review_job,
                 stable_text=None, repeatable_reading=None))
