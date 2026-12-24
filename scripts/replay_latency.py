"""Measure saved-game recognition through real engine hints, without platform actions.

Requires local retained logs and OCR/VLM services. Client margins are reconstructed
from board crops; this is regression evidence, not a continuous live-game test.
"""
from collections import Counter
import argparse
import hashlib
import heapq
import itertools
import json
from pathlib import Path
import sys
import tempfile
import time
from types import MethodType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from PIL import Image
from live_evaluation.app import EvaluationApp
from live_evaluation.assistant_flow import AssistanceWorkflow
from live_evaluation.candidates import load_candidates
from live_evaluation.engine_adapter import EngineAdapter
from live_evaluation.geometry import BoardGeometry
from live_evaluation.recognition import LocalRecognizer
from live_evaluation.recording import SessionRecorder, read_session
from tests.test_live_assistance import WorkflowTests


def reconstruct(session,event):
    payload=event['payload'];g=BoardGeometry.from_dict(payload['diagnostics']['geometry'])
    margin=min(g.file_spacing,g.rank_spacing)*.5
    # Original evidence exporter used floor-rounded client coordinates.
    image=Image.new('RGB',(max(1290,int(g.right+margin+1)),max(820,int(g.bottom+margin+1))),'#e6e0d4')
    image.paste(Image.open(session/payload['frame']['path']).convert('RGB'),
                (max(0,int(g.left-margin)),max(0,int(g.top-margin))))
    return image,g


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--session',default='20261028T150309-92df7a7f7a')
    parser.add_argument('--output',type=Path,default=Path('data/live_diagnostics/latency/pipeline.json'))
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    session=root/'data/live_sessions'/args.session;source=session/'events.jsonl'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    events={e['seq']:e for e in map(json.loads,source.read_text(encoding='utf-8').splitlines())}
    spec=next(s for s in load_candidates(root/'configs/candidates.json',root) if s.id=='default-live-3s')
    report={'source_session':args.session,'source_events_sha256':digest,'budget_ms_per_side':spec.budget_ms,
            'platform_clicks':0,'reconstructed_client_margins':True,
            'poll_ms':700,'validation_capture_delay_ms':120,'drain_ms':80,'cases':[]}
    with EngineAdapter(spec,root) as adapter,tempfile.TemporaryDirectory(prefix='jieqi-latency-') as temporary:
        for seed_seq,target_seq,square in ((41,43,'f0'),(285,294,'e1'),(419,421,'d0'),(453,455,'d1')):
            seed,g=reconstruct(session,events[seed_seq]);target,_=reconstruct(session,events[target_seq])
            recognizer=LocalRecognizer();previous=recognizer.observe(seed,geometry=g,need_viewer=False)
            app=WorkflowTests().app();app.adapter=adapter;app.recognizer=recognizer
            app.info=SimpleNamespace(hwnd=4,left=0,top=0,width=target.width,height=target.height)
            app.geometry=previous.geometry;app.image=target;app._observation=previous
            app._session_candidate_id=spec.id;app._session_viewer='b';app._recognition_failure_frames=0
            app._persist_recognition=MethodType(AssistanceWorkflow._persist_recognition,app)
            app._save_evidence=MethodType(EvaluationApp._save_evidence,app)
            displayed={};started=time.monotonic();scheduled=[];sequence=itertools.count()
            def schedule(delay,callback):
                heapq.heappush(scheduled,(time.monotonic()+delay/1000,next(sequence),callback))
            def pump():
                while scheduled and scheduled[0][0]<=time.monotonic():
                    _,_,callback=heapq.heappop(scheduled);callback()
            app.root=SimpleNamespace(after=schedule)
            app.capture=MethodType(EvaluationApp.capture,app)
            def display():
                for side,result in getattr(app,'_analysis_results',{}).items():
                    if result.get('suggestion') and side not in displayed:
                        displayed[side]=round((time.monotonic()-started)*1000,1)
            app._sync=display
            with SessionRecorder(Path(temporary)/str(target_seq),{'viewer':'b','mode':'manual','candidate':spec.fingerprint()}) as recorder:
                app.recorder=recorder
                with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.assistant_flow.windows.capture_window',return_value=target) as capture:
                    deadline=started+40
                    app._poll();app._drain()
                    while len(displayed)<2:
                        if time.monotonic()>deadline:
                            raise TimeoutError((target_seq,app.status_var.get(),app._observation.diagnostics()))
                        pump();time.sleep(.01)
                    app.monitoring=False
                    while app._jobs:
                        pump();time.sleep(.01)
                recorded=read_session(recorder.directory)['events']
                assert app._snapshot.position.board==tuple(events[target_seq]['payload']['board_labels']),target_seq
                app._execute.assert_not_called()
                report['cases'].append({'seed_seq':seed_seq,'target_seq':target_seq,'formerly_blocking_square':square,
                    'display_ms_by_side':displayed,'captures_including_search_monitoring':capture.call_count,
                    'event_counts':dict(Counter(e['type'] for e in recorded)),
                    'verification':[e['payload'] for e in recorded if e['type']=='analysis_gate' and e['payload']['state']=='accepted'],
                    'timings':[e['payload']['timing'] for e in recorded if e['type']=='analysis_recommendation'],
                    'board_matches_recorded_labels':True})
                print(json.dumps(report['cases'][-1],ensure_ascii=False),flush=True)
    report['source_events_unchanged']=hashlib.sha256(source.read_bytes()).hexdigest()==digest
    assert report['source_events_unchanged']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
