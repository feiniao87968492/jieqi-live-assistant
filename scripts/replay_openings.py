"""Replay the two locally retained, labelled opening crops without platform actions."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from PIL import Image
from live_evaluation.candidates import load_candidates
from live_evaluation.controller import LiveController
from live_evaluation.engine_adapter import EngineAdapter
from live_evaluation.observed_state import ObservedPosition
from live_evaluation.recognition import LocalRecognizer,ScreenObservation
from live_evaluation.recording import SessionRecorder
from live_evaluation.synchronization import plan_sync


CASES=[('20261028T042852-f0a61553d8','000006-initial-1f37027a5d.png','g3g4A',True),
       ('20261028T035049-00d91a2785','000004-initial-12774c09c4.png','g3g4R',False)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('data/live_diagnostics/opening-replay.json'))
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    spec=load_candidates(root/'configs/candidates.json',root)[0]
    report={'schema':'local-opening-replay-v1','platform_clicks':0,'independent_platform_samples':0,
            'original_sessions_unchanged':True,'cases':[]}
    with EngineAdapter(spec,root) as adapter,TemporaryDirectory(prefix='jieqi-opening-replay-') as temp:
        for sid,frame,token,red_bottom in CASES:
            session=root/'data/live_sessions'/sid;path=session/'frames'/frame
            log_path=session/'events.jsonl';before=hashlib.sha256(log_path.read_bytes()).hexdigest()
            source=Image.open(path).convert('RGB')
            case={'session':sid,'truth':token,'variants':[],'viewer_source':'explicit_for_replay',
                  'automatic_viewer_evaluation':'not_possible_from_board_only_crop'}
            variants=[('original',1,(0,0,0,0)),('client_margins',1,(10,300,8,246)),
                      ('smaller',.65,(35,100,70,100)),('larger',1.25,(70,180,20,230))]
            for name,scale,padding in variants:
                recognizer=LocalRecognizer.from_file(root/'configs/vision.json')
                resized=source.resize((round(source.width*scale),round(source.height*scale)),Image.Resampling.BICUBIC)
                l,t,r,b=padding;image=Image.new('RGB',(resized.width+l+r,resized.height+t+b),'#38434d');image.paste(resized,(l,t))
                started=time.monotonic();observation=recognizer.observe(image,need_viewer=False)
                elapsed=round((time.monotonic()-started)*1000,1)
                expected=ObservedPosition.initial().apply_token(token)
                wrong=sum(a!=b for a,b in zip(observation.board,expected.board))
                known_wrong=sum(a!='?' and a!=b for a,b in zip(observation.board,expected.board))
                result={'name':name,'size':list(image.size),'synthetic':name!='original',
                    'complete':observation.complete,'unknown_squares':observation.board.count('?'),
                    'wrong_squares':wrong,'wrong_known_squares':known_wrong,'elapsed_ms':elapsed,
                    'correct_orientation':bool(observation.geometry and observation.geometry.red_bottom==red_bottom),
                    'viewer_confirmations':1,'runs':[]}
                assert observation.complete and wrong==0 and result['correct_orientation'],(sid,name,observation.diagnostics())
                recheck=recognizer.observe(image,geometry=observation.geometry,allow_vlm=False,need_viewer=False)
                assert recheck.complete and recheck.board==expected.board
                for viewer in ('w','b'):
                    position=ObservedPosition.initial(viewer);legal=adapter.legal_moves(position)
                    decision=plan_sync(position,observation,legal,initial_verified=False)
                    assert decision.action=='opening' and decision.move+decision.revealed==token
                    metadata={'candidate':spec.fingerprint(),'mode':'manual','viewer':viewer,
                              'platform':'offline_replay','rules':'skyrule_Jieqi'}
                    recorder=SessionRecorder(Path(temp),metadata)
                    try:
                        controller=LiveController(position,spec.id,'manual',recorder)
                        controller.confirm_move(decision.move,legal_moves=legal,revealed=decision.revealed,
                            evidence={'source':'offline_labelled_replay'})
                        assert controller.position.history==(token,) and controller.position.side_to_move=='b'
                        negative=plan_sync(controller.position,ScreenObservation(scene='occluded'),[],initial_verified=True)
                        assert negative.action=='wait' and controller.position.history==(token,)
                        # Query the actual engine only for our black turn.
                        suggestion=adapter.suggest(controller.position,budget_ms=2000) if viewer=='b' else None
                        if suggestion:controller.set_suggestion(suggestion,suggestion.info['legal_moves'])
                        result['runs'].append({'viewer':viewer,'side_to_move':controller.position.side_to_move,
                            'history':list(controller.position.history),'phase':controller.phase,
                            'engine_suggestion':suggestion.move if suggestion else None,
                            'unknown_frame_false_appends':0})
                    finally:recorder.close()
                case['variants'].append(result)
                print(sid,name,elapsed,'ms; 90/90 squares; both viewer turns verified',flush=True)
            report['cases'].append(case)
            assert hashlib.sha256(log_path.read_bytes()).hexdigest()==before
    report['passed']=True
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(args.output.resolve())


if __name__=='__main__':main()
