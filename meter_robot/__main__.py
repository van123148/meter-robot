import argparse,json,os,time
from pathlib import Path
from .core import Reader,Gate

def main():
    from .measurement_units import INSPECTION_QUANTITIES, QUANTITIES, normalize_target
    from .patrol import build_station_reader, default_kind_for_engine, validate_station, warmup_reader
    from .station_frame import StationFrame, decision
    from .station_guard import apply_station_guard, validate_guard_config
    from .capture_quality import validate_quality_config
    from .roi import validate_alignment
    p=argparse.ArgumentParser()
    p.add_argument('--config',default=Path(__file__).resolve().parents[1]/'config/default.json')
    p.add_argument('--patrol-config',default=None,help='multi-station patrol JSON config file')
    p.add_argument('--station-id',default=None,help='station_id to load from --patrol-config')
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--image')
    inputs.add_argument('--camera')
    p.add_argument('--output',default='runs')
    p.add_argument('--engine',choices=['auto','remote','components','local-vlm','hybrid-digital','lcd-decimal','display-dot','display-search','display-auto','industrial-led','utm-level','electrical-lite','dial-thermometer','indicator','switch','oil-level','rolling-counter','double-pointer'],default=None)
    p.add_argument('--kind',choices=['auto','pointer','digital','linear','indicator','switch','knife_switch','oil_level','rolling_digits','double_pointer'])
    scene=p.add_mutually_exclusive_group()
    scene.add_argument('--all-instruments',action='store_true',help='verify and return each instrument in a frame (auto engine)')
    scene.add_argument('--auto-scene',action='store_true',help='choose single or multiple instruments from the image')
    quantities=p.add_mutually_exclusive_group()
    quantities.add_argument('--quantity',choices=QUANTITIES,nargs='+',metavar='QUANTITY',
                            help='accept one or more measured quantities by their visible units')
    quantities.add_argument('--inspection',action='store_true',help='select current, temperature and voltage together')
    p.add_argument('--cpu-threads',type=int,default=1,help='CPU worker threads for local inspection readers')
    p.add_argument('--time-budget',type=float,default=None,help='per-frame time budget in seconds for live/bounded inference')
    p.add_argument('--stale-timeout',type=float,default=None,help='override live frame staleness timeout in seconds')
    p.add_argument('--confirm-frames',type=int,default=None,help='consecutive matching frames required for stream confirmation')
    p.add_argument('--burst-frames',type=int,default=None,help='stationary stop-and-read mode, up to N frames; explicit stale timeout still applies')
    p.add_argument('--roi-bbox',default=None,help='station ROI crop in normalized x1,y1,x2,y2 format')
    p.add_argument('--assume-configured-unit',action='store_true',help='for fixed unitless LED stations, confirm and evaluate alarms using configured station unit')
    p.add_argument('--camera-preview',action='store_true',help='quick automatic camera preview; never confirms readings or alarms')
    p.add_argument('--isolate-reader',action='store_true',help='keep the automatic reader in a restartable child process')
    p.add_argument('--watchdog-seconds',type=float,default=None,help='worker hard limit in seconds, default 30 when isolated')
    p.add_argument('--reader-restarts',type=int,default=None,help='max worker replacements, default 3 when isolated')
    p.add_argument('--enable-alarm',action='store_true',help='evaluate configured low/high/state alarm thresholds on local readings')
    p.add_argument('--low',type=float,default=None,help='override lower alarm threshold')
    p.add_argument('--high',type=float,default=None,help='override upper alarm threshold')
    p.add_argument('--alarm-unit',default=None,help='override expected engineering unit for threshold evaluation')
    p.add_argument('--vlm-unit',action='store_true',help='enable local Qwen3-VL-2B fallback for missing LCD screen units')
    p.add_argument('--no-annotated',action='store_true',help='skip writing annotated.jpg in --image mode')
    p.add_argument('--gpu',action='store_true');p.add_argument('--adapter');a=p.parse_args()
    import math
    if (a.patrol_config is None) != (a.station_id is None):
        p.error('--patrol-config and --station-id must be provided together')
    station_preset=None
    if a.patrol_config is not None:
        from .patrol import get_station, load_patrol_config
        try:
            station_preset=get_station(load_patrol_config(a.patrol_config),a.station_id)
        except (ValueError,KeyError,OSError) as error:
            p.error(str(error))
    explicit_engine=a.engine is not None
    if a.engine is None:
        a.engine=station_preset['engine'] if station_preset is not None else 'auto'
    if station_preset and not (a.auto_scene or a.all_instruments):
        a.auto_scene=station_preset.get('auto_scene',False)
        a.all_instruments=station_preset.get('all_instruments',False)
    if a.camera_preview:
        if a.engine!='auto' or a.kind not in ('auto',None) or a.all_instruments or a.quantity or a.inspection or a.vlm_unit:
            p.error('--camera-preview requires the automatic engine without a preset quantity, instrument or type')
        if a.enable_alarm or a.alarm_unit is not None or a.low is not None or a.high is not None or a.assume_configured_unit or a.burst_frames is not None:
            p.error('--camera-preview cannot evaluate alarm or burst station settings')
        a.auto_scene=True
    if a.stale_timeout is not None and (not math.isfinite(a.stale_timeout) or a.stale_timeout<=0):
        p.error('--stale-timeout must be finite and positive')
    if a.confirm_frames is not None and a.confirm_frames<1:
        p.error('--confirm-frames must be positive')
    if a.burst_frames is not None and a.burst_frames<1:
        p.error('--burst-frames must be positive')
    if a.isolate_reader and a.engine!='auto':p.error('--isolate-reader requires --engine auto')
    if (a.watchdog_seconds is not None or a.reader_restarts is not None) and not a.isolate_reader:
        p.error('--watchdog-seconds and --reader-restarts require --isolate-reader')
    if a.watchdog_seconds is not None and not (math.isfinite(a.watchdog_seconds) and a.watchdog_seconds>0):
        p.error('--watchdog-seconds must be finite and positive')
    if a.reader_restarts is not None and a.reader_restarts<0:p.error('--reader-restarts must be nonnegative')
    if a.time_budget is not None and (not math.isfinite(a.time_budget) or a.time_budget<0):
        p.error('--time-budget must be finite and nonnegative')
    if a.cpu_threads < 1:p.error('--cpu-threads must be positive')
    explicit_kind=a.kind is not None
    if a.kind is None:
        a.kind='pointer' if a.engine in ('remote','local-vlm') else default_kind_for_engine(a.engine)
    if a.engine!='auto' and (a.kind == 'linear') != (a.engine == 'utm-level'):
        p.error('utm-level requires a linear centimetre tape')
    if a.adapter and a.engine!='local-vlm':p.error('--adapter requires --engine local-vlm')
    if a.engine not in ('remote','local-vlm'):
        for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
            os.environ[variable] = str(a.cpu_threads)
        import cv2
        cv2.setNumThreads(a.cpu_threads)
        if a.engine not in ('electrical-lite','indicator','oil-level','double-pointer') and not a.isolate_reader:
            import torch
            torch.set_num_threads(a.cpu_threads)
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    if station_preset is not None:
        # A station with no limits must not inherit the demo's 0..1 alarm bounds.
        if Path(a.config).resolve() == Path(p.get_default('config')).resolve():
            for key in ('low','high','alarm_states'):
                cfg.pop(key,None)
        cfg.update(station_preset)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if not explicit_kind and not a.camera_preview and cfg.get('kind') in ('auto','pointer','digital','linear','indicator','switch','knife_switch','oil_level','rolling_digits','double_pointer'):
        if station_preset is not None or not explicit_engine:
            a.kind=cfg['kind']
    if a.camera_preview and any(cfg.get(k) for k in ('enable_alarm','use_vlm_unit','station_id','target_quantity','target_face','active_range','assume_configured_unit','burst_mode')):
        p.error('--camera-preview cannot use alarm or measurement presets')
    if a.time_budget is not None:cfg['time_budget_s']=a.time_budget
    if a.stale_timeout is not None:cfg['stale_timeout_s']=a.stale_timeout
    if a.confirm_frames is not None:cfg['confirm_frames']=a.confirm_frames
    if a.burst_frames is not None:
        cfg['burst_mode']=True
        cfg['burst_frames']=a.burst_frames
    if a.assume_configured_unit:cfg['assume_configured_unit']=True
    if a.roi_bbox is not None:cfg['roi_bbox']=a.roi_bbox
    if cfg.get('roi_bbox') is not None:
        from .roi import parse_roi_bbox
        try:
            cfg['roi_bbox']=parse_roi_bbox(cfg['roi_bbox'])
        except ValueError as error:
            p.error(str(error))
    if a.enable_alarm or a.low is not None or a.high is not None or a.alarm_unit is not None:cfg['enable_alarm']=True
    if a.low is not None:cfg['low']=a.low
    if a.high is not None:cfg['high']=a.high
    if a.alarm_unit is not None:cfg['unit']=a.alarm_unit
    try:
        selection=a.quantity if a.quantity is not None else cfg.get('target_quantity')
        target=normalize_target(INSPECTION_QUANTITIES if a.inspection else selection)
    except ValueError as error:
        p.error(str(error))
    if target is not None and a.engine not in ('auto','industrial-led'):
        p.error('quantity selection requires a supported quantity and the auto or industrial-led engine')
    if a.all_instruments and a.engine!='auto':
        p.error('--all-instruments requires the auto engine')
    if a.auto_scene and (a.engine!='auto' or a.kind!='auto'):
        p.error('--auto-scene requires automatic engine and type')
    cfg.update(engine=a.engine,kind=a.kind,target_quantity=target,auto_scene=a.auto_scene,
               all_instruments=a.all_instruments,use_vlm_unit=a.vlm_unit or bool(cfg.get('use_vlm_unit')))
    try:
        if cfg.get('defer_review') and not cfg.get('station_id'):
            cfg['station_id']=cfg.get('asset_id')
        if station_preset or cfg.get('station_id') or cfg.get('defer_review'):
            cfg=validate_station(cfg)
        else:
            cfg=validate_guard_config(validate_quality_config(validate_alignment(cfg)))
    except ValueError as error:
        p.error(str(error))
    gate=Gate(cfg)
    if a.engine=='auto' and (a.isolate_reader or a.camera_preview):
        options=dict(gpu=a.gpu,target_quantity=target,time_budget_s=cfg.get('time_budget_s'),
                     use_vlm_unit=cfg['use_vlm_unit'],all_instruments=a.all_instruments,
                     auto_scene=a.auto_scene,camera_preview=a.camera_preview)
        if a.isolate_reader:
            from .guarded_reader import GuardedReader
            reader=GuardedReader(cpu_threads=a.cpu_threads,watchdog_s=a.watchdog_seconds or 30.,
                                 max_restarts=3 if a.reader_restarts is None else a.reader_restarts,**options)
        else:
            from .auto_reader import AutoMeterReader
            reader=AutoMeterReader(**options)
    elif a.engine=='local-vlm':
        from .local_vlm import LocalVLMReader
        reader=LocalVLMReader(adapter=a.adapter)
    elif a.engine=='remote':
        reader=Reader(cfg)
    else:
        if a.engine in ('electrical-lite','dial-thermometer') and a.kind!='pointer':
            p.error('pointer reader requires --kind pointer')
        if default_kind_for_engine(a.engine)=='digital' and a.kind!='digital':
            p.error('display reader requires --kind digital')
        reader=build_station_reader(cfg,gpu=a.gpu)
        if a.camera and station_preset:
            warmup_reader(reader,cfg)
    kind_arg=a.kind if a.engine in ('auto','components','switch','local-vlm') else None
    use_view=bool(cfg.get('station_id') or cfg.get('roi_bbox') or cfg.get('capture_quality'))
    if use_view and not hasattr(reader,'read_frame') and (cfg.get('roi_bbox') or cfg.get('capture_quality')):
        p.error('Selected reader cannot process station crops or capture quality checks')
    view=StationFrame(cfg) if a.image and use_view else None
    def run(path):
        start=time.monotonic()
        raw_img=None
        try:
            if a.engine=='remote':
                result=gate.update(reader.read(path))
            else:
                if view is not None and hasattr(reader,'read_frame'):
                    import cv2, numpy as np
                    raw_img=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                    if raw_img is None:raise ValueError('Cannot decode image')
                    result=view.read(reader,raw_img,kind_arg,budget=cfg.get('time_budget_s'))
                else:
                    result=apply_station_guard(reader.read(path,a.kind),cfg)
                result['inference_ms']=round((time.monotonic()-start)*1000,1)
                result['decision']=decision(result)
                allow_single=not cfg.get('station_id') or cfg.get('confirm_frames',3)==1
                if result['decision']=='pending' and allow_single:
                    result['decision']='single_candidate'
                if cfg.get('enable_alarm'):
                    from .alarm import evaluate_threshold
                    tc=evaluate_threshold(result,cfg,confirmed=result['decision']=='single_candidate')
                    result['threshold_check']=tc
                    result['alarm']=tc['alarm']
                else:
                    result['alarm']=None
                result['acceptance_passed']=False
        except Exception as e:
            gate.history.clear(); result={'status':'error','decision':'error','alarm':None,
                                          'acceptance_passed':False,'error':type(e).__name__+': '+str(e)}
        if cfg.get('station_id'):result['station_id']=cfg['station_id']
        result.update(timestamp=time.time(),asset_id=cfg['asset_id']); print(json.dumps(result,ensure_ascii=False))
        with (out/'events.jsonl').open('a',encoding='utf8') as f: f.write(json.dumps(result,ensure_ascii=False)+'\n')
        if a.image and not a.no_annotated and Path(path).is_file():
            try:
                import cv2, numpy as np
                from .visualize import render_annotated
                if raw_img is None:raw_img=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                if raw_img is not None:
                    vis=render_annotated(raw_img,result,cfg=cfg)
                    ok,encoded=cv2.imencode('.jpg',vis)
                    if ok:(out/'annotated.jpg').write_bytes(encoded.tobytes())
            except Exception:
                pass
        return result
    if a.isolate_reader:
        with reader:
            if a.image:run(a.image)
            else:
                from .video import run_video
                run_video(a.camera,reader,out,cfg,kind=a.kind)
        return
    if a.image: run(a.image); return
    if hasattr(reader,'read_frame'):
        from .video import run_video
        run_video(a.camera,reader,out,cfg,kind=kind_arg)
        return
    import cv2
    cap=cv2.VideoCapture(int(a.camera) if a.camera.isdigit() else a.camera)
    if not cap.isOpened(): raise RuntimeError('camera unavailable')
    try:
        while True:
            ok,frame=cap.read()
            if not ok: raise RuntimeError('camera disconnected')
            # Best-effort buffer discard; a deployment capture worker must enforce frame age.
            for _ in range(3):
                ok,new=cap.read()
                if ok: frame=new
            path=out/'latest.jpg'
            ok,encoded=cv2.imencode('.jpg',frame)
            if not ok:raise RuntimeError('frame encoding failed')
            path.write_bytes(encoded.tobytes()); r=run(path)
            if 'bbox' in r:
                h,w=frame.shape[:2]; x,y,u,v=r['bbox']; color=(0,0,255) if r['alarm'] else (0,200,255)
                cv2.rectangle(frame,(int(x*w),int(y*h)),(int(u*w),int(v*h)),color,2)
                cv2.putText(frame,f"{r['kind']} {r.get('value')} {r.get('unit','')} {r['status']} alarm={r['alarm']}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
            ok,encoded=cv2.imencode('.jpg',frame)
            if not ok:raise RuntimeError('annotated frame encoding failed')
            (out/'annotated.jpg').write_bytes(encoded.tobytes())
    except KeyboardInterrupt: pass
    finally: cap.release()
if __name__=='__main__': main()
