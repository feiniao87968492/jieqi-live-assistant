"""One-click startup, delayed side choice, recovery and recognition contracts."""
from dataclasses import replace
from pathlib import Path
import queue
import threading
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from live_evaluation.app import EvaluationApp
from live_evaluation.controller import LiveController
from live_evaluation.geometry import BoardGeometry
from live_evaluation.local_http import local_url
from live_evaluation.observed_state import ObservedPosition
from live_evaluation.recognition import GridLocator, LocalRecognizer, ScreenObservation
from live_evaluation.synchronization import plan_sync


G=BoardGeometry(40,40,612,683)


def observed(position,viewer=None):
    return ScreenObservation('board',G,position.board,(.95,)*90,viewer,.95 if viewer else 0)


class Var:
    def __init__(self,value=''):self.value=value
    def set(self,value):self.value=value
    def get(self):return self.value


class SynchronizationTests(unittest.TestCase):
    def test_red_first_move_is_synchronized_for_either_player(self):
        for viewer in ('w','b'):
            for reveal in ('R','A'):
                with self.subTest(viewer=viewer,reveal=reveal):
                    p=ObservedPosition.initial(viewer);o=observed(p.apply('g3g4',reveal))
                    decision=plan_sync(p,o,['g3g4'],initial_verified=False)
                    self.assertEqual((decision.action,decision.move,decision.revealed),('opening','g3g4',reveal))

    def test_legality_does_not_choose_the_revealed_identity(self):
        p=ObservedPosition.initial('b')
        o=observed(p.apply('g3g4','A'));labels=list(o.board);labels[42]='?'
        o=replace(o,board=tuple(labels))
        self.assertEqual(plan_sync(p,o,['g3g4'],initial_verified=False).action,'wait')

    def test_more_than_one_missing_move_requests_a_snapshot_root(self):
        p=ObservedPosition.initial('w');o=observed(p.apply('g3g4','A').apply('a6a5','p'))
        self.assertEqual(plan_sync(p,o,['g3g4','a3a4'],initial_verified=False).action,'snapshot')

    def test_orientation_is_independent_of_player_side(self):
        p=ObservedPosition.initial('b');o=observed(p)
        self.assertTrue(o.geometry.red_bottom)
        self.assertEqual(plan_sync(p,o,[],initial_verified=False).action,'initial')
        self.assertEqual(plan_sync(p,replace(o,viewer='w',viewer_confidence=.95),[],initial_verified=False).action,'conflict')

    def test_invalid_observations_never_enter_a_confirmed_position(self):
        for kwargs in ({'board':('.',)*89},{'board':('z',)*90},{'confidence':(float('nan'),)*90},
                       {'viewer':'red'},{'viewer_confidence':float('inf')},{'scene':'arbitrary'}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):ScreenObservation(**kwargs)
        self.assertFalse(ScreenObservation().complete)


class RecognitionContractTests(unittest.TestCase):
    def test_valid_previous_lattice_is_kept_when_global_fit_aliases_two_files(self):
        from live_evaluation.vision import BoardOrientationDetection
        image=Image.open(Path(__file__).resolve().parents[1]/'live_evaluation/assets/highlighted-edge-opening.png').convert('RGB')
        recognizer=LocalRecognizer();prior,circles=recognizer.locator.locate(image)
        prior=replace(prior,red_bottom=False)
        wrong=replace(prior,left=prior.left-2*prior.file_spacing,right=prior.right-2*prior.file_spacing)
        with patch.object(recognizer.locator,'locate',return_value=(wrong,circles)), \
             patch.object(recognizer.orientation,'detect',return_value=BoardOrientationDetection(False,.99,{'source':'visible_home_king_glyphs'})), \
             patch.object(recognizer,'glyphs',return_value=[{'text':'仕','confidence':.99}]):
            observation=recognizer.observe(image,geometry=prior,allow_vlm=False,need_viewer=False)
        self.assertEqual(observation.board,ObservedPosition.initial().apply('h0g2','A').board)
        self.assertAlmostEqual(observation.geometry.left,prior.left,delta=2)

    def test_axis_fit_allows_piece_rims_nearly_touching_on_the_grid(self):
        from live_evaluation.recognition import _fit_axis
        position=ObservedPosition.initial().apply('g0e2','N').apply('c6c5','p').apply('i3i4','R')
        cells=[(i%9,i//9) for i,piece in enumerate(position.board) if piece!='.']
        for axis,count in ((0,9),(1,10)):
            for radius in (28,30,31):
                with self.subTest(axis=axis,radius=radius):
                    result=_fit_axis([80+cell[axis]*60 for cell in cells],count,radius,800)
                    self.assertIsNotNone(result)
                    self.assertAlmostEqual(result[0],80,delta=1)
                    self.assertAlmostEqual(result[1],60,delta=1)

    def test_large_piece_rims_locate_without_smaller_decorative_circles(self):
        source=Image.new('RGB',(730,840),'#d5af7b');draw=ImageDraw.Draw(source)
        for col in range(9):draw.line((70+col*70,60,70+col*70,690),fill='#926938',width=2)
        for row in range(10):draw.line((70,60+row*70,630,60+row*70),fill='#926938',width=2)
        board=ObservedPosition.initial().apply('g0e2','N').apply('c6c5','p').apply('i3i4','R').board
        for i,piece in enumerate(board):
            if piece=='.':continue
            col,rank=i%9,i//9;x,y=70+col*70,60+rank*70
            draw.ellipse((x-34,y-34,x+34,y+34),fill='#a65d48',outline='#75481d',width=2)
        for scale in (.75,1,1.25):
            with self.subTest(scale=scale):
                image=source.resize((round(source.width*scale),round(source.height*scale)),Image.Resampling.BICUBIC)
                geometry,circles=GridLocator().locate(image)
                self.assertIsNotNone(geometry)
                self.assertEqual(len(circles),32)
                for key,value in (('left',70),('top',60),('right',630),('bottom',690)):
                    self.assertAlmostEqual(getattr(geometry,key),value*scale,delta=2)

    def test_loopback_transport_rejects_remote_urls_and_credentials(self):
        for url in ('https://127.0.0.1:8765','http://127.0.0.1.evil:8765','http://example.com',
                    'http://user:secret@localhost:8765','http://localhost:8765?token=x'):
            with self.subTest(url=url),self.assertRaises(ValueError):local_url(url)
        self.assertEqual(local_url('http://127.0.0.1:8766/'),'http://127.0.0.1:8766')

    def test_vision_geometry_must_be_finite_and_have_lattice_proportions(self):
        image=Image.new('RGB',(700,900))
        for values in ([0,0,1,.1],[0,0,float('nan'),1],[-1,0,1,1],[True,0,1,1],None):
            with self.subTest(values=values),self.assertRaises(ValueError):LocalRecognizer.normalized_geometry(values,image)

    def test_vlm_side_inside_the_board_is_rejected(self):
        r=LocalRecognizer();o=observed(ObservedPosition.initial())
        result=r._apply_vlm(Image.new('RGB',(653,716)),o,
            {'viewer':'b','viewer_evidence':'black piece at bottom','viewer_box':[.45,.9,.55,.98]}, {})
        self.assertIsNone(result.viewer)

    def test_vlm_conflicting_with_a_credible_ocr_glyph_remains_unknown(self):
        r=LocalRecognizer();p=ObservedPosition.initial();o=observed(p.apply('g3g4','A'))
        labels=list(o.board);labels[42]='?'
        o=replace(o,board=tuple(labels),evidence={'glyph_readings':{'42':{'text':'車','confidence':.8,'red':True}}})
        result=r._apply_vlm(Image.new('RGB',(653,716)),o,{'glyphs':{'g4':'仕'}},{'g4':'42'})
        self.assertEqual(result.board[42],'?')

    def test_vlm_recovers_rook_and_horse_when_ocr_read_non_chess_characters(self):
        image=Image.new('RGB',(653,716))
        for glyph,kind,alternatives in (
            ('俥','R',[{'text':'倬','confidence':.677},{'text':'陣','confidence':.562}]),
            ('傌','N',[{'text':'碼','confidence':.367},{'text':'码','confidence':.61}]),
        ):
            for red in (True,False):
                with self.subTest(glyph=glyph,red=red):
                    r=LocalRecognizer();o=observed(ObservedPosition.initial().apply('g3g4',kind))
                    labels=list(o.board);labels[42]='?'
                    reading={**alternatives[0],'red':red,'alternatives':alternatives}
                    o=replace(o,board=tuple(labels),evidence={'glyph_readings':{'42':reading}})
                    result=r._apply_vlm(image,o,{'glyphs':{'g4':glyph}},{'g4':'42'})
                    self.assertEqual(result.board[42],kind if red else kind.lower())
                    self.assertTrue(result.complete)
                    self.assertGreaterEqual(result.confidence[42],.70)
                    self.assertLess(result.confidence[42],.90)
                    self.assertEqual(result.evidence['glyph_readings']['42'],reading)
                    self.assertEqual(result.evidence['glyph_resolutions']['42']['source'],'vlm_only')
                    x,y=G.point('g4');radius=round(min(G.file_spacing,G.rank_spacing)*.28)
                    crop=image.crop((x-radius,y-radius,x+radius,y+radius)).resize((160,160),Image.Resampling.BICUBIC)
                    with patch('live_evaluation.recognition.request_json') as request:
                        entry=r.glyphs([crop])[0]
                    request.assert_not_called()
                    self.assertEqual(entry['text'],glyph)
                    self.assertEqual(entry['confidence'],result.confidence[42])

    def test_board_completeness_and_unread_squares_share_the_relaxed_threshold(self):
        o=observed(ObservedPosition.initial())
        for score,complete in ((.69,False),(.70,True),(.86,True)):
            with self.subTest(score=score):
                scores=list(o.confidence);scores[27]=score
                result=replace(o,confidence=tuple(scores))
                self.assertEqual(result.complete,complete)
                self.assertEqual(result.unread_squares,() if complete else ('a3',))

    def test_glyph_only_vlm_request_cannot_identify_the_player(self):
        r=LocalRecognizer();image=Image.new('RGB',(653,1000));o=observed(ObservedPosition.initial().apply('g3g4','A'))
        labels=list(o.board);labels[42]='?'
        o=replace(o,board=tuple(labels),evidence={'glyph_readings':{'42':{'text':'仕','confidence':.8,'red':True}}})
        reply={'choices':[{'message':{'content':'{"glyphs":{"g4":"仕"},"viewer":"b","viewer_box":[0.1,0.85,0.2,0.95],"viewer_evidence":"a black player marker"}'}}]}
        with patch('live_evaluation.recognition.request_json',return_value=reply) as request:
            result=r._vlm(image,o)
            cached=r._vlm(image,o)
        self.assertTrue(result.complete)
        self.assertIsNone(result.viewer);self.assertIsNone(cached.viewer)
        request.assert_called_once()

    def test_vlm_cannot_confirm_a_square_outside_the_four_supplied_crops(self):
        r=LocalRecognizer();image=Image.new('RGB',(653,1000));o=observed(ObservedPosition.initial())
        labels=list(o.board);indices=(27,29,31,33,35)
        for i in indices:labels[i]='?'
        o=replace(o,board=tuple(labels),evidence={'glyph_readings':{
            str(i):{'text':'兵','confidence':.8,'red':True} for i in indices}})
        reply={'choices':[{'message':{'content':'{"glyphs":{"a3":"兵","i3":"兵"}}'}}]}
        with patch('live_evaluation.recognition.request_json',return_value=reply):
            for result in (r._vlm(image,o),r._vlm(image,o)):
                self.assertEqual(result.board[27],'P')
                self.assertEqual(result.board[35],'?')

    def test_a_service_outage_can_recover_on_the_same_screenshot(self):
        r=LocalRecognizer();image=Image.new('RGB',(653,716));p=ObservedPosition.initial()
        o=observed(p.apply('g3g4','A'));labels=list(o.board);labels[42]='?'
        o=replace(o,board=tuple(labels),evidence={'glyph_readings':{'42':{'text':'仕','confidence':.8,'red':True}}})
        with patch('live_evaluation.recognition.time.monotonic',return_value=100), \
             patch('live_evaluation.recognition.request_json',side_effect=RuntimeError('Loading model')) as request:
            self.assertFalse(r._vlm(image,o).complete);self.assertFalse(r._vlm(image,o).complete)
            request.assert_called_once()
        reply={'choices':[{'message':{'content':'{"glyphs":{"g4":"仕"}}'}}]}
        with patch('live_evaluation.recognition.time.monotonic',return_value=106), \
             patch('live_evaluation.recognition.request_json',return_value=reply) as request:
            self.assertTrue(r._vlm(image,o).complete);request.assert_called_once()

    def test_blank_or_occluded_window_has_no_board(self):
        for color in ('white','black'):
            with self.subTest(color=color):
                self.assertIsNone(GridLocator().locate(Image.new('RGB',(800,1200),color))[0])

    def test_circle_lattice_and_occupancy_survive_scaling_and_margins(self):
        source=Image.new('RGB',(730,840),'#d5af7b');draw=ImageDraw.Draw(source)
        for col in range(9):draw.line((70+col*70,60,70+col*70,690),fill='#926938',width=2)
        for row in range(10):draw.line((70,60+row*70,630,60+row*70),fill='#926938',width=2)
        board=ObservedPosition.initial().board
        for rank in range(10):
            for col in range(9):
                if board[rank*9+col]=='.':continue
                x,y=70+col*70,60+(9-rank)*70
                draw.ellipse((x-26,y-26,x+26,y+26),fill='#e8bc72',outline='#75481d',width=3)
                draw.ellipse((x-21,y-21,x+21,y+21),outline='#926938',width=2)
        for scale in (.65,1.2):
            with self.subTest(scale=scale):
                image=source.resize((round(source.width*scale),round(source.height*scale)),Image.Resampling.BICUBIC)
                g,circles=GridLocator().locate(image)
                self.assertIsNotNone(g);self.assertEqual(len(circles),32)
                for key,expected in [('left',70),('top',60),('right',630),('bottom',690)]:
                    self.assertAlmostEqual(getattr(g,key),expected*scale,delta=2)


class WorkflowTests(unittest.TestCase):
    def test_invalid_snapshot_logs_the_validation_gate_and_square(self):
        app=self.app();labels=list(ObservedPosition.initial().board);labels[7]='x'
        o=replace(observed(ObservedPosition.initial()),board=tuple(labels))
        app._begin_snapshot(o)
        gates=[call.args[1] for call in app.recorder.append.call_args_list if call.args[0]=='analysis_gate']
        self.assertTrue(gates)
        self.assertEqual((gates[-1]['stage'],gates[-1]['state']),('snapshot_validation','waiting'))
        self.assertIn('h0',gates[-1]['reason'])

    def test_failed_fresh_capture_logs_why_a_readable_board_did_not_start_analysis(self):
        app=self.app();o=observed(ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p'))
        app.recognizer.observe.return_value=ScreenObservation(scene='occluded')
        with patch('live_evaluation.snapshot_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.snapshot_flow.windows.capture_window',return_value=app.image):
            app._begin_snapshot(o);self.drain(app)
        gates=[call.args[1] for call in app.recorder.append.call_args_list if call.args[0]=='analysis_gate']
        self.assertTrue(gates)
        self.assertEqual((gates[-1]['stage'],gates[-1]['state'],gates[-1]['reason']),
                         ('fresh_capture','waiting','fresh_board_incomplete'))
        self.assertEqual(gates[-1]['unread_squares'],list(ScreenObservation().unread_squares))
        self.assertFalse(getattr(app,'_snapshot',None))

    def test_regular_capture_does_not_wait_for_a_player_only_vlm_request(self):
        app=self.app();app._request_hint=Mock();app._begin_snapshot=Mock()
        app._set_window_fields=Mock();app._render=Mock();app._observation=None
        app._observation_time=0;app._recognition_failure_frames=0
        board=ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p')
        observation=observed(board)
        def read(_image,**kwargs):
            if kwargs.get('need_viewer',True):raise RuntimeError('player-only VLM blocks board tracking')
            return observation
        app.recognizer.observe=Mock(side_effect=read)
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
            for _ in range(2):
                app._capture_assistance()
                while app._jobs:self.drain(app)
        app._begin_snapshot.assert_called_once()
        self.assertEqual(app._begin_snapshot.call_args.args[0].board,observation.board)

    def app(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app._generation=1;app._screen_generation=0;app._action_generation=0
        app._jobs=set();app._results=queue.Queue();app._closing=False
        app._cancel=threading.Event();app.root=SimpleNamespace(after=lambda *_:None)
        app.info=SimpleNamespace(hwnd=4,left=100,top=50,width=653,height=716)
        app.geometry=G;app.image=Image.new('RGB',(653,716));app._image_live=True
        app.controller=None;app.initial_verified=False;app.monitoring=True;app.loop_var=Var(True)
        app._snapshot=None;app._analysis_results={};app._analysis_legal={};app._analysis_side=None
        app._session_mode='manual';app._session_candidate_id='default';app._session_viewer='unknown'
        app.viewer_var=Var('auto');app.red_bottom=Var(True);app.status_var=Var();app.screen_var=Var();app.geometry_var=Var()
        app.footer=Var();app._assist_notice='';app._last_labels=None;app._stable_count=0
        app._observation_signature=None;app._legal_cache=None;app._ack_deadline=None
        app.recorder=SimpleNamespace(finished=False,append=Mock(),save_frame=Mock(return_value={'path':'evidence.png'}))
        app.adapter=SimpleNamespace(legal_moves=lambda _p:['g3g4','a3a4','a6a5'])
        app.recognizer=SimpleNamespace(observe=Mock())
        app._sync=lambda:None;app._render=lambda:None;app._set_session_controls=lambda _:None
        app._set_window_fields=lambda:None;app._persist_recognition=lambda _:None
        app._save_evidence=lambda *_,**__:None
        app._request_hint=Mock();app._execute=Mock();app.capture=Mock()
        return app

    def drain(self,app):
        result=app._results.get(timeout=3);app._results.put(result);app._drain()

    def test_unknown_viewer_midgame_starts_public_analysis_without_a_dialog(self):
        app=self.app();p=ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p')
        o=observed(p);app.recognizer.observe.return_value=o
        app._request_analysis=Mock()
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
            app._assistance_observed(o);app._assistance_observed(o);self.drain(app)
        self.assertIsNone(app.controller)
        self.assertEqual(app._snapshot.position.board,p.board)
        self.assertIsNone(app._snapshot.turn)
        app._request_analysis.assert_called()
        app._execute.assert_not_called()

    def test_automatic_viewer_writes_valid_platform_evidence_to_real_session(self):
        from live_evaluation.recording import SessionRecorder, read_session
        for source, evidence in (
            ('tiantian_avatar_borders',{'viewer_detection':{'details':{'regions':[[1,2,10,12],[20,22,30,32]]}}}),
            ('local_vlm_marker',{'vlm':{'viewer_box':[.1,.01,.2,.03],'viewer_evidence':'red player marker'}}),
        ):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                app=self.app()
                with SessionRecorder(Path(directory),{'viewer':'unknown','mode':'manual','candidate':{'id':'default'}}) as recorder:
                    app.recorder=recorder
                    p=ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p')
                    app._assistance_observed(replace(observed(p,'b'),viewer_source=source,evidence=evidence))
                    self.assertTrue(app.monitoring)
                    state=read_session(recorder.directory)
                    self.assertEqual(state['viewer'],'b')
                    event=next(e for e in state['events'] if e['type']=='viewer_identified')
                    self.assertEqual(event['payload']['source'],'platform')
                    self.assertEqual(event['payload']['evidence']['method'],source)
                    self.assertIn('frame',event['payload']['evidence'])

    def test_manual_viewer_and_turn_promote_snapshot_with_clicks_disabled(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._choose_assistance_side('b')
        self.assertIsNone(app.controller)
        app._choose_analysis_turn('b')
        self.assertEqual((app.controller.position.viewer,app.controller.position.side_to_move),('b','b'))
        self.assertEqual(app.controller.mode,'manual')
        self.assertTrue(app.initial_verified)
        app._execute.assert_not_called()

    def test_explicit_auto_enable_requires_resolved_clear_unpaused_position(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._snapshot_auto_blocked=True;app._finish_pending=False
        app._enable_snapshot_auto()
        self.assertIsNone(app.controller)
        app._choose_assistance_side('w');app._choose_analysis_turn('w')
        with patch('live_evaluation.app.windows.click_point') as click:
            EvaluationApp._execute(app)
            click.assert_not_called()
        self.assertEqual(app.controller.mode,'manual')
        app._observation=ScreenObservation(scene='occluded')
        app._enable_snapshot_auto()
        self.assertEqual(app.controller.mode,'manual')
        app._observation=observed(app.controller.position)
        app._pause();app._enable_snapshot_auto()
        self.assertEqual(app.controller.mode,'manual')
        app._resume();app._enable_snapshot_auto()
        self.assertEqual(app.controller.mode,'auto')
        self.assertFalse(app._snapshot_auto_blocked)

    def test_invalid_stable_snapshot_waits_without_replacing_current_record(self):
        app=self.app();p=ObservedPosition.initial()
        app.controller=LiveController(p,'default','manual',app.recorder)
        app.initial_verified=True;app._legal_cache=(p.position_hash,['g3g4'])
        board=list(p.board);board[4]='.'
        o=replace(observed(p),board=tuple(board))
        app._assistance_observed(o);app._assistance_observed(o)
        self.assertEqual(app.controller.position,p)
        self.assertNotIn('snapshot_sync',app._jobs)
        self.assertIn('需复核',app.status_var.get())

    def test_disconnected_stable_board_replaces_old_controller_and_clicks(self):
        app=self.app();p=ObservedPosition.initial()
        app.controller=LiveController(p,'default','auto',app.recorder)
        app.initial_verified=True;app._session_viewer='w'
        app._legal_cache=(p.position_hash,['g3g4','a3a4'])
        o=observed(p.apply('g3g4','R').apply('a6a5','p'))
        app.recognizer.observe.return_value=o;app._request_analysis=Mock()
        old=app.controller
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
            app._assistance_observed(o);app._assistance_observed(o);self.drain(app)
        self.assertIsNone(app.controller)
        self.assertEqual(app._snapshot.position.board,o.board)
        self.assertTrue(old._stop.is_set())
        self.assertEqual(old.mode,'manual')
        app._execute.assert_not_called()

    def test_each_side_analysis_publishes_separately_and_one_terminal_does_not_pause(self):
        from live_evaluation.snapshot import PendingAnalysis
        from live_evaluation.engine_adapter import EngineTerminalPosition
        from live_evaluation.contracts import MoveSuggestion
        app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._analysis_results={};app._analysis_legal={}
        def suggest(p,**_):
            if p.side_to_move=='w':raise EngineTerminalPosition('stm_loss','w',['a3a4'])
            return MoveSuggestion('a6a5',p.position_hash,'default',info={'legal_moves':['a6a5']})
        app.adapter.suggest=suggest
        published=[];app._sync=lambda:published.append(set(app._analysis_results))
        app._request_analysis();self.drain(app)
        self.assertIn('w',app._analysis_results)
        self.assertEqual(app._analysis_legal['w'],[])
        if 'b' not in app._analysis_results:self.drain(app)
        self.assertIn({'w'},published)
        self.assertEqual(app._analysis_results['b']['suggestion'].move,'a6a5')
        self.assertTrue(app.monitoring)
        app._execute.assert_not_called()

    def test_request_button_can_retry_a_failed_analysis_on_unchanged_board(self):
        from live_evaluation.snapshot import PendingAnalysis
        from live_evaluation.contracts import MoveSuggestion
        app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._analysis_results={'w':{'status':'timeout'},'b':{'status':'timeout'}}
        app._analysis_legal={}
        app.adapter.suggest=lambda p,**_:MoveSuggestion('a3a4' if p.viewer=='w' else 'a6a5',
            p.position_hash,'default',info={'legal_moves':['a3a4' if p.viewer=='w' else 'a6a5']})
        EvaluationApp._request_hint(app)
        self.assertIn('analysis',app._jobs)
        self.drain(app)
        if 'b' not in app._analysis_results:self.drain(app)
        self.assertTrue(all('suggestion' in app._analysis_results[s] for s in ('w','b')))

    def test_pause_discards_pending_analysis_result(self):
        from live_evaluation.snapshot import PendingAnalysis
        from live_evaluation.contracts import MoveSuggestion
        app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._analysis_results={};app._analysis_legal={}
        app.adapter.suggest=lambda p,**_:MoveSuggestion('a3a4',p.position_hash,'default',info={'legal_moves':['a3a4']})
        app._request_analysis();app._pause();self.drain(app)
        self.assertEqual(app._analysis_results,{})

    def test_confirming_a_paused_analysis_does_not_resume_controller(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._pause();app._choose_assistance_side('w');app._choose_analysis_turn('w')
        self.assertFalse(app.monitoring)
        self.assertEqual(app.controller.phase,'paused')

    def test_pending_analysis_rejects_a_conflicting_platform_viewer(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._session_viewer='w';app.viewer_var.set('w')
        app._assistance_observed(observed(ObservedPosition.initial(),'b'))
        self.assertFalse(app.monitoring)
        app._execute.assert_not_called()

    def test_repeating_manual_viewer_during_unresolved_turn_does_not_write_twice(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._choose_assistance_side('b');app._choose_assistance_side('b')
        identified=[call for call in app.recorder.append.call_args_list if call.args[0]=='viewer_identified']
        self.assertEqual(len(identified),1)

    def test_selecting_our_side_keeps_its_finished_result_and_hides_the_opponent(self):
        from live_evaluation.snapshot import PendingAnalysis
        from live_evaluation.contracts import MoveSuggestion
        for viewer in ('w','b'):
            with self.subTest(viewer=viewer):
                app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
                app._analysis_results={side:{'suggestion':MoveSuggestion(move,
                    app._snapshot.for_side(side).position_hash,'default'),'legal':[move]}
                    for side,move in (('w','a3a4'),('b','a6a5'))}
                own=app._analysis_results[viewer]
                app._analysis_legal={'w':['a3a4'],'b':['a6a5']}
                app._choose_assistance_side(viewer)
                self.assertEqual(app._analysis_results,{viewer:own})
                self.assertIsNone(app._snapshot.turn)
                self.assertIsNone(app.controller)
                text=app._analysis_hint_text()
                self.assertIn('假设红方走' if viewer=='w' else '假设黑方走',text)
                self.assertNotIn('假设黑方走' if viewer=='w' else '假设红方走',text)
                app.adapter.suggest=Mock(side_effect=AssertionError('finished own result needs no new search'))
                app._request_analysis()
                app.adapter.suggest.assert_not_called()

    def test_side_selection_preserves_an_ongoing_own_search_and_cancels_the_opponent(self):
        from live_evaluation.snapshot import PendingAnalysis
        from live_evaluation.contracts import MoveSuggestion
        from live_evaluation.engine_adapter import EngineCancelled
        for viewer in ('w','b'):
            with self.subTest(viewer=viewer):
                app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
                app._analysis_results={};app._analysis_legal={}
                entered=threading.Event();release=threading.Event();calls=[];tokens=[]
                def suggest(position,*,cancel_event):
                    side=position.side_to_move;calls.append(side);tokens.append(cancel_event);entered.set()
                    if len(calls)==1:release.wait(3)
                    if cancel_event.is_set():raise EngineCancelled('side selected')
                    move='a3a4' if side=='w' else 'a6a5'
                    return MoveSuggestion(move,position.position_hash,'default',info={'legal_moves':[move]})
                app.adapter.suggest=suggest
                try:
                    app._request_analysis();self.assertTrue(entered.wait(.5))
                    app._choose_assistance_side(viewer)
                    self.assertEqual(tokens[0].is_set(),viewer=='b')
                    release.set()
                    while app._jobs:self.drain(app)
                    app._request_analysis()
                    while app._jobs:self.drain(app)
                    self.assertEqual(calls,['w'] if viewer=='w' else ['w','b'])
                    self.assertEqual(set(app._analysis_results),{viewer})
                    published=[c.args[1]['side_assumption'] for c in app.recorder.append.call_args_list
                               if c.args[0]=='analysis_recommendation']
                    self.assertEqual(published,[viewer])
                finally:
                    app.monitoring=False;release.set()
                    while app._jobs:self.drain(app)

    def test_unique_move_from_unknown_turn_promotes_known_viewer(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();board=ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p').board
        app._snapshot=PendingAnalysis.start(board)
        app._session_viewer='b';app.viewer_var.set('b');app.initial_verified=True
        app._analysis_legal={'w':['a3a4'],'b':['c6c5']}
        after=app._snapshot.for_side('b').apply('c6c5','r')
        o=observed(after);app.recognizer.observe.return_value=o
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
            app._assistance_observed(o);app._assistance_observed(o);self.drain(app)
        self.assertIsNone(app._snapshot)
        self.assertEqual(app.controller.position.history,('c6c5r',))
        self.assertEqual(app.controller.position.side_to_move,'w')
        self.assertEqual(app.controller.mode,'manual')

    def test_opponent_move_is_tracked_after_searching_only_our_side(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();board=ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p').board
        app._snapshot=PendingAnalysis.start(board)
        app._session_viewer='w';app.viewer_var.set('w');app.initial_verified=True
        app._analysis_legal={'w':['a3a4']}
        app.adapter.legal_moves=Mock(return_value=['c6c5'])
        after=app._snapshot.for_side('b').apply('c6c5','r')
        observation=observed(after);app.recognizer.observe.return_value=observation
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
            app._assistance_observed(observation);app._assistance_observed(observation);self.drain(app)
        self.assertEqual(app.controller.position.history,('c6c5r',))
        self.assertEqual((app.controller.position.viewer,app.controller.position.side_to_move),('w','w'))
        app.adapter.legal_moves.assert_called_once()
        self.assertEqual(app.adapter.legal_moves.call_args.args[0].side_to_move,'b')
        app._request_hint.assert_called_once()

    def test_overriding_observed_turn_starts_a_new_segment_before_resetting_history(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();board=ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p').board
        app._snapshot=PendingAnalysis.start(board).advance('b','c6c5','r')
        app._choose_analysis_turn('b')
        self.assertEqual(app._snapshot.position.history,())
        starts=[call for call in app.recorder.append.call_args_list if call.args[0]=='analysis_started']
        self.assertEqual(len(starts),1)
        self.assertTrue(starts[0].args[1]['history_incomplete'])

    def test_snapshot_hint_shows_the_actual_recognition_or_validation_blocker(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();position=ObservedPosition.initial()
        app._snapshot=PendingAnalysis.start(position.board)
        app.phase_var=Var();app.hint_var=Var();app.hint_button=Mock()
        app.history_text=Mock();app._history_display=None
        for notice in ('正在复核 1 格字形：g9；高级工具可确认公开揭子',
                       '当前棋盘需复核：可见棋子超过标准库存'):
            with self.subTest(notice=notice):
                board=list(position.board);board[87]='?'
                app._observation=replace(observed(position),board=tuple(board))
                app._assist_notice=notice
                app._sync_assistance()
                self.assertEqual(app.hint_var.get(),notice)
                self.assertEqual(app.hint_button.configure.call_args.kwargs['state'],'disabled')

    def test_native_tk_panel_renders_two_hypotheses_and_independent_turn_controls(self):
        import tkinter as tk
        from tkinter import ttk
        from live_evaluation.snapshot import PendingAnalysis
        app=self.app();window=tk.Tk();window.withdraw();self.addCleanup(window.destroy)
        app.root=window;app.tk=tk;app.ttk=ttk;app.specs=[SimpleNamespace(label='default')];app.data_root=Path('sessions')
        app._history_display=None
        app._build()
        app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
        app._analysis_results={'w':{'status':'无合法着法'},'b':{'status':'正在分析'}}
        app._observation=observed(ObservedPosition.initial())
        app._sync_assistance()
        self.assertIn('假设红方走',app.hint_var.get())
        self.assertIn('假设黑方走',app.hint_var.get())
        self.assertIn('历史不完整',app.analysis_warning_var.get())
        self.assertTrue(all(str(b['state'])=='normal' for b in app.turn_buttons))

    def test_known_player_can_record_result_while_turn_is_unresolved(self):
        from live_evaluation.recording import SessionRecorder, read_session
        from live_evaluation.snapshot import PendingAnalysis
        with tempfile.TemporaryDirectory() as directory:
            app=self.app();app.info=None;app.adapter=None;app._finish_pending=False
            app.outcome_var=Var('胜');app._session_viewer='w'
            app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
            with SessionRecorder(Path(directory),{'viewer':'w','mode':'manual','candidate':{'id':'default'}}) as recorder:
                app.recorder=recorder;app._launch=lambda _name,work,done,_kind:done(work())
                with patch('tkinter.messagebox.askyesno',return_value=True):app._finish()
                self.assertEqual(read_session(recorder.directory)['platform_outcome'],'win')
                self.assertTrue(recorder.finished)

    def test_delayed_viewer_bootstrap_exports_observed_opening(self):
        from live_evaluation.recording import SessionRecorder, read_session, session_summary
        with tempfile.TemporaryDirectory() as directory:
            app=self.app();o=observed(ObservedPosition.initial().apply('g3g4','R'))
            app._request_analysis=Mock();app.recognizer.observe.return_value=o
            with SessionRecorder(Path(directory),{'viewer':'unknown','mode':'manual','candidate':{'id':'default'}}) as recorder:
                app.recorder=recorder
                with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
                    app._assistance_observed(o);app._assistance_observed(o);self.drain(app)
                app._choose_assistance_side('b')
                self.assertEqual(app.controller.position.history,('g3g4R',))
                self.assertEqual(session_summary(read_session(recorder.directory))['confirmed_moves'],1)

    def test_failed_move_evidence_keeps_pending_history_at_last_durable_position(self):
        from live_evaluation.recording import SessionRecorder
        from live_evaluation.snapshot import PendingAnalysis, restore_analysis_state
        with tempfile.TemporaryDirectory() as directory:
            app=self.app();board=ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p').board
            before=PendingAnalysis.start(board);app._snapshot=before
            app._analysis_legal={'w':['a3a4'],'b':['c6c5']}
            after=before.for_side('b').apply('c6c5','r');o=observed(after)
            app.recognizer.observe.return_value=o;app._save_evidence=Mock(side_effect=OSError('disk full'))
            with SessionRecorder(Path(directory),{'viewer':'unknown','mode':'manual','candidate':{'id':'default'}}) as recorder:
                app.recorder=recorder
                recorder.append('analysis_started',{'analysis':before.to_dict(),'history_incomplete':True})
                with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
                    app._track_analysis(o);self.drain(app)
                self.assertFalse(app.monitoring)
                self.assertEqual(app._snapshot,before)
                _,restored,_=restore_analysis_state(recorder.events,'unknown','manual')
                self.assertEqual(restored,app._snapshot)

    def test_snapshot_sync_records_running_after_initial_viewer_pause(self):
        from live_evaluation.recording import SessionRecorder, read_session
        with tempfile.TemporaryDirectory() as directory:
            app=self.app();o=observed(ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p'))
            app.recognizer.observe.return_value=o;app._request_analysis=Mock()
            with SessionRecorder(Path(directory),{'viewer':'w','mode':'manual','candidate':{'id':'default'}}) as recorder:
                app.recorder=recorder;app._session_viewer='w'
                app.controller=LiveController(ObservedPosition.initial(),'default',recorder=recorder)
                app.controller.pause('Viewer identified; verify initial position')
                with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
                    app._begin_snapshot(o);self.drain(app)
                self.assertTrue(app.monitoring)
                self.assertEqual(read_session(recorder.directory)['session_status'],'running')

    def test_delayed_manual_side_selection_synchronizes_first_move_without_extra_toggle(self):
        for viewer in ('w','b'):
            with self.subTest(viewer=viewer):
                app=self.app();p=ObservedPosition.initial(viewer);o=observed(p.apply('g3g4','A'))
                app.recognizer.observe.return_value=o
                app._assistance_observed(o)
                self.assertIsNone(app.controller);self.assertTrue(app.monitoring)
                app._choose_assistance_side(viewer)
                self.assertTrue(app.monitoring);app.capture.assert_called_once()
                with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
                    app._assistance_observed(o);app._assistance_observed(o);self.drain(app)
                self.assertTrue(app.initial_verified)
                self.assertEqual(app.controller.position.history,('g3g4A',))
                self.assertEqual(app.controller.position.side_to_move,'b')
                self.assertEqual(app.controller.phase,'waiting_our_turn' if viewer=='b' else 'waiting_opponent')
                self.assertTrue(app.loop_var.get());self.assertTrue(app.monitoring)

    def test_fresh_screen_change_cannot_commit_the_previous_opening(self):
        app=self.app();p=ObservedPosition.initial('b');o=observed(p.apply('g3g4','R'),'b')
        app.recognizer.observe.return_value=ScreenObservation(scene='occluded')
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
            app._assistance_observed(o);app._assistance_observed(o);self.drain(app)
        self.assertFalse(app.initial_verified);self.assertEqual(app.controller.position.history,())
        self.assertTrue(app.monitoring)

    def test_initial_red_and_black_start_without_confirmation_dialog(self):
        for viewer in ('w','b'):
            with self.subTest(viewer=viewer):
                app=self.app();o=observed(ObservedPosition.initial(viewer),viewer)
                app.recognizer.observe.return_value=o
                with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
                    app._assistance_observed(o);app._assistance_observed(o);self.drain(app)
                self.assertTrue(app.initial_verified)
                self.assertEqual(app.controller.position.viewer,viewer)
                self.assertEqual(app.controller.position.history,())

    def test_occlusion_recovers_and_only_clear_new_frames_request_a_hint(self):
        app=self.app();p=ObservedPosition.initial()
        app.controller=LiveController(p,'default');app.initial_verified=True
        app._assistance_observed(ScreenObservation(scene='occluded'))
        self.assertTrue(app.monitoring);self.assertEqual(app.controller.phase,'waiting_our_turn')
        app._request_hint.assert_not_called()
        app._assistance_observed(observed(p));app._request_hint.assert_not_called()
        app._assistance_observed(observed(p));app._request_hint.assert_called_once()

    def test_explicit_pause_is_not_undone_by_a_clear_observation(self):
        app=self.app();p=ObservedPosition.initial();app.controller=LiveController(p,'default');app.initial_verified=True
        app._pause();app._assistance_observed(observed(p));app._assistance_observed(observed(p))
        self.assertFalse(app.monitoring);self.assertEqual(app.controller.phase,'paused')
        app._request_hint.assert_not_called();app._execute.assert_not_called()

    def test_incomplete_board_names_the_unread_squares(self):
        app=self.app();o=observed(ObservedPosition.initial())
        labels=list(o.board);labels[27]='?';labels[29]='?'
        app._assistance_observed(replace(o,board=tuple(labels)))
        self.assertIn('a3',app.status_var.get())
        self.assertIn('c3',app.status_var.get())
        self.assertIn('2',app.status_var.get())
        app._request_hint.assert_not_called();app._execute.assert_not_called()

    def test_low_confidence_known_label_is_reported_as_unread(self):
        app=self.app();o=observed(ObservedPosition.initial())
        scores=list(o.confidence);scores[27]=.69
        app._assistance_observed(replace(o,confidence=tuple(scores)))
        self.assertIn('a3',app.status_var.get())
        self.assertIn('1',app.status_var.get())

    def test_refresh_clears_vision_caches_and_keeps_confirmed_history_paused(self):
        app=self.app();p=ObservedPosition.initial('b').apply('g3g4','R')
        app.controller=LiveController(p,'default');app.initial_verified=True
        app._pause();app.recognizer.reset_cache=Mock()
        app._observation=observed(p);app._last_labels=p.board;app._stable_count=2
        app._refresh_recognition()
        app.recognizer.reset_cache.assert_called_once();app.capture.assert_called_once()
        self.assertIs(app.controller.position,p)
        self.assertEqual(app.controller.phase,'paused')
        self.assertFalse(app.monitoring);self.assertFalse(app.loop_var.get())
        self.assertIsNone(app._observation);self.assertIsNone(app._last_labels)
        self.assertEqual(app._stable_count,0)
        app._execute.assert_not_called();app._request_hint.assert_not_called()

    def test_refresh_during_recognition_discards_old_result_and_queues_one_capture(self):
        app=self.app();app.recognizer.reset_cache=Mock();calls=[]
        app.root.after=lambda _delay,callback:calls.append(callback)
        release=threading.Event();received=[]
        app._launch('recognize',lambda:(release.wait(3),observed(ObservedPosition.initial()))[1],received.append)
        try:
            app._refresh_recognition();app._refresh_recognition()
            app.recognizer.reset_cache.assert_not_called();app.capture.assert_not_called()
            self.assertEqual(len(calls),1)
        finally:release.set()
        self.drain(app)
        self.assertEqual(received,[])
        calls[0]()
        app.recognizer.reset_cache.assert_called_once();app.capture.assert_called_once()

    def test_refresh_cannot_interrupt_a_move_or_history_update(self):
        for job in ('execute','confirm','correct','assist_sync','initial_check','finish','start','restore','platform_start'):
            with self.subTest(job=job):
                app=self.app();app.recognizer.reset_cache=Mock();app._jobs.add(job)
                app._refresh_recognition()
                app.capture.assert_not_called();app.recognizer.reset_cache.assert_not_called()

    def test_refresh_requires_a_selected_window(self):
        app=self.app();app.info=None;app.recognizer.reset_cache=Mock()
        app._refresh_recognition()
        app.capture.assert_not_called();app.recognizer.reset_cache.assert_not_called()

    def test_paused_refresh_reports_completion_without_resuming(self):
        app=self.app();p=ObservedPosition.initial()
        app.controller=LiveController(p,'default');app.initial_verified=True
        app._pause();app.recognizer.reset_cache=Mock()
        app._refresh_recognition();app._assistance_observed(observed(p))
        self.assertIn('刷新完成',app.status_var.get())
        self.assertIn('读全',app.status_var.get())
        self.assertFalse(app.monitoring);self.assertEqual(app.controller.phase,'paused')
        app._execute.assert_not_called();app._request_hint.assert_not_called()

    def test_old_recognition_is_discarded_after_manual_side_selection(self):
        app=self.app();received=[]
        app._launch('recognize',lambda:observed(ObservedPosition.initial(),'w'),received.append)
        result=app._results.get(timeout=3);app._results.put(result)
        app._choose_assistance_side('b');app._drain()
        self.assertEqual(received,[]);self.assertEqual(app.controller.position.viewer,'b')

    def test_resize_relocates_without_resetting_authorized_history(self):
        app=self.app();p=ObservedPosition.initial('b').apply('g3g4','R')
        app.controller=LiveController(p,'default');app.initial_verified=True
        moved=SimpleNamespace(hwnd=4,left=200,top=80,width=800,height=1000)
        app.recognizer.observe.return_value=ScreenObservation(scene='occluded')
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=moved):
            app._assistance_frame((moved,Image.new('RGB',(800,1000)),''));self.drain(app)
        self.assertIs(app.info,moved);self.assertIsNone(app.geometry)
        self.assertEqual(app.controller.position,p);self.assertTrue(app.monitoring)


if __name__=='__main__':unittest.main()
