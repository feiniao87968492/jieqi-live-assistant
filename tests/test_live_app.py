"""Regressions for async desktop coordinator boundaries, without desktop clicks."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import queue
import threading
import time
import unittest

from live_evaluation.app import EvaluationApp, dispose_async_session
from live_evaluation.controller import LiveController
from live_evaluation.observed_state import ObservedPosition
from live_evaluation.engine_adapter import EngineTerminalPosition
from live_evaluation.vision import ViewerDetection, ViewerDetector
from PIL import Image
from unittest.mock import Mock, patch


class Var:
    def __init__(self,value=''):self.value=value
    def set(self,value):self.value=value
    def get(self):return self.value


class Closeable:
    def __init__(self):self.closed=False
    def close(self,**kwargs):self.closed=True


class AppBoundaryTests(unittest.TestCase):
    def test_execution_fresh_check_uses_the_recognizer_board_threshold(self):
        from live_evaluation.geometry import BoardGeometry
        from live_evaluation.recognition import ScreenObservation
        for score,accepted in ((.69,False),(.75,True)):
            with self.subTest(score=score):
                app=self.async_app();app._finish_pending=False
                app.controller.mode='auto';app.controller.suggestion=SimpleNamespace(move='a3a4')
                app.controller.execute=Mock()
                app.info=SimpleNamespace(hwnd=4,left=0,top=0,width=700,height=800)
                app.geometry=BoardGeometry(40,40,600,670)
                observation=ScreenObservation('board',app.geometry,app.controller.position.board,(score,)*90)
                app.recognizer=SimpleNamespace(observe=Mock(return_value=observation))
                app._launch=lambda _name,work,done,_kind:done(work())
                with patch('live_evaluation.app.windows.focus_window'), \
                     patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(700,800))), \
                     patch('live_evaluation.app.windows.get_window',return_value=app.info):
                    app._execute()
                self.assertEqual(app.controller.execute.called,accepted)

    def async_app(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app.controller=LiveController(ObservedPosition.initial(),'default','manual')
        app.recorder=None;app.adapter=None;app.info=None;app.geometry=None
        app._generation=1;app._screen_generation=0;app._action_generation=0
        app._jobs=set();app._results=queue.Queue();app._closing=False
        app._cancel=threading.Event();app.monitoring=True;app.loop_var=Var(True)
        app.status_var=Var();app.outcome_var=Var('未知');app.footer=Var()
        app.viewer_var=Var('auto');app.viewer_detector=ViewerDetector()
        app._set_session_controls=lambda _active:None
        app._sync=lambda:None;app.root=SimpleNamespace(after=lambda *_:None)
        return app

    def await_job(self,app):
        result=app._results.get(timeout=3)
        app._results.put(result)

    def start_app(self):
        app=self.async_app();app.controller=None;app.monitoring=False
        app.info=SimpleNamespace(hwnd=4,left=0,top=0,width=32,height=32)
        app.specs=[SimpleNamespace(id='default',label='default',
            fingerprint=lambda:{'candidate_id':'default','fingerprint':'frozen'})]
        app._window_items=[app.info];app._image_live=True
        app.image=Image.new('RGB',(32,32),'white');app._image_time=time.monotonic()
        app.detector=SimpleNamespace(detect=lambda _image:1.0)
        app.candidate_combo=SimpleNamespace(current=lambda:0)
        app.mode_var=Var('auto');app.record_var=Var();app.project_root=Path('.')
        app.data_root=Path('sessions');app.initial_verified=False
        return app

    def test_resume_uses_new_cancel_token_without_rearming_old_work(self):
        app=self.async_app()
        old_cancel=app._cancel
        app._pause()
        app._resume()
        self.assertTrue(old_cancel.is_set())
        self.assertIsNot(app._cancel,old_cancel)
        self.assertFalse(app._cancel.is_set())
        self.assertEqual(app.controller.phase,'waiting_our_turn')

    def test_pause_drops_pending_initial_and_move_confirmations(self):
        for name in ('initial_check','confirm'):
            with self.subTest(job=name):
                app=self.async_app();received=[]
                app._launch(name,lambda:'old frame',received.append)
                self.await_job(app)
                app._pause();app._drain()
                self.assertEqual(received,[])
                self.assertEqual(app.controller.phase,'paused')
                self.assertFalse(app.monitoring)
                self.assertNotIn(name,app._jobs)

    def test_correction_drops_old_rule_judgment_in_same_session(self):
        app=self.async_app()
        def terminal():raise EngineTerminalPosition('draw','w',['a3a4'])
        app._launch('hint',terminal,lambda _:None,'model')
        self.await_job(app)
        app.controller.correct_history(['a3a4P'],reason='Correct actual platform history')
        app._drain()
        self.assertEqual(app.outcome_var.get(),'未知')
        self.assertEqual(app.controller.position.history,('a3a4P',))
        self.assertEqual(app.controller.reason,'History corrected; verify platform before resuming')

    def test_terminal_proposed_history_does_not_adjudicate_actual_position(self):
        app=self.async_app();events=[]
        app.recorder=SimpleNamespace(append=lambda name,payload:events.append(name))
        app.controller.recorder=app.recorder
        def legal(position,**_kwargs):
            if position.history:raise EngineTerminalPosition('draw','b',['a6a5'])
            return ['a3a4']
        app.adapter=SimpleNamespace(legal_moves=legal)
        app.history_text=SimpleNamespace(get=lambda *_:'a3a4P a6a5p')
        app._correct();self.await_job(app);app._drain()
        self.assertEqual(app.controller.position.history,())
        self.assertEqual(app.outcome_var.get(),'未知')
        self.assertNotIn('rule_adjudication',events)
        self.assertIn('failure',events)

    def test_geometry_change_drops_old_capture_failure(self):
        app=self.async_app()
        def fail():raise RuntimeError('Old window was unavailable')
        app._launch('capture',fail,lambda _:None,'recognition')
        self.await_job(app)
        app._screen_generation+=1
        app._drain()
        self.assertEqual(app.controller.phase,'waiting_our_turn')
        self.assertTrue(app.monitoring)

    def test_current_rule_judgment_is_still_delivered(self):
        app=self.async_app()
        def terminal():raise EngineTerminalPosition('draw','w',['a3a4'])
        app._launch('hint',terminal,lambda _:None,'model')
        self.await_job(app);app._drain()
        self.assertEqual(app.outcome_var.get(),'和')
        self.assertEqual(app.controller.phase,'paused')

    def test_restored_session_displays_its_frozen_candidate_mode_and_viewer(self):
        app=self.async_app();app.controller=None
        app.info=SimpleNamespace(hwnd=42);app.data_root=Path('sessions');app.project_root=Path('.')
        app.mode_var=Var('manual');app.viewer_var=Var('w');app.record_var=Var()
        selected=[];frozen=[]
        app.candidate_combo=SimpleNamespace(current=selected.append)
        app._set_session_controls=lambda active:frozen.append((active,app.mode_var.get(),app.viewer_var.get()))
        app.specs=[SimpleNamespace(id='default'),SimpleNamespace(
            id='other',fingerprint=lambda:{'fingerprint':'frozen'})]
        recorder=SimpleNamespace(metadata={'candidate':{'candidate_id':'other','fingerprint':'frozen'},
            'mode':'auto','viewer':'b'},events=[{'type':'initial_confirmed','payload':{}}],
            directory=Path('sessions/restored'),append=lambda *_:None,close=lambda:None)
        app._launch=lambda _name,work,done,_kind:done(work())
        with patch('tkinter.filedialog.askdirectory',return_value='sessions/restored'), \
             patch('live_evaluation.app.SessionRecorder.resume',return_value=recorder), \
             patch('live_evaluation.app.EngineAdapter',return_value=Closeable()):
            app._restore()
        self.assertEqual(selected,[1])
        self.assertEqual(frozen,[(True,'auto','b')])
        self.assertEqual(app.controller.phase,'paused')
        self.assertFalse(app.monitoring)
        self.assertFalse(app.loop_var.get())

    def test_restored_resolved_opening_analysis_keeps_explicit_auto_enable_available(self):
        from live_evaluation.snapshot import PendingAnalysis
        app=self.async_app();app.controller=None
        app.info=SimpleNamespace(hwnd=42);app.data_root=Path('sessions');app.project_root=Path('.')
        app.mode_var=Var('manual');app.viewer_var=Var('w');app.record_var=Var()
        app.candidate_combo=SimpleNamespace(current=lambda _:None)
        app.specs=[SimpleNamespace(id='default',fingerprint=lambda:{'fingerprint':'frozen'})]
        p=ObservedPosition.initial('b').apply('g3g4','R')
        events=[{'type':'analysis_started','payload':{'analysis':PendingAnalysis(p,'b').to_dict()}},
                {'type':'analysis_resolved','payload':{'position':p.to_dict()}}]
        recorder=SimpleNamespace(metadata={'candidate':{'candidate_id':'default','fingerprint':'frozen'},
            'mode':'auto','viewer':'b'},events=events,directory=Path('sessions/restored'),
            append=lambda *_:None,close=lambda:None)
        app._launch=lambda _name,work,done,_kind:done(work())
        with patch('tkinter.filedialog.askdirectory',return_value='sessions/restored'), \
             patch('live_evaluation.app.SessionRecorder.resume',return_value=recorder), \
             patch('live_evaluation.app.EngineAdapter',return_value=Closeable()):app._restore()
        self.assertTrue(app._snapshot_auto_blocked)
        self.assertEqual(app.controller.mode,'manual')
        self.assertEqual(app.controller.phase,'paused')

    def test_vision_confirmation_requires_fresh_matching_successor(self):
        before=ObservedPosition.initial();after=before.apply('a3a4',revealed='P')
        for label,labels,confidence,accepted in (
            ('unchanged',before.board,(1.0,)*90,False),
            ('unknown',('?',)*90,(0.0,)*90,False),
            ('uncertain',after.board,(0.5,)*90,False),
            ('confirmed',after.board,(1.0,)*90,True),
        ):
            with self.subTest(frame=label):
                app=self.async_app();events=[]
                app.recorder=SimpleNamespace(append=lambda name,payload:events.append((name,payload)))
                app.controller.recorder=app.recorder
                app.adapter=SimpleNamespace(legal_moves=lambda _:['a3a4'])
                app.info=SimpleNamespace(hwnd=42);app.geometry=object()
                observations=[]
                app.bank=SimpleNamespace(observe=lambda frame,geometry:(
                    observations.append(frame) or (labels,confidence)))
                app._save_evidence=lambda *_a,**_k:{'path':'frames/current.png','sha256':'0'*64}
                app.move_var=Var();app.reveal_var=Var();app.captured_var=Var()
                live=Image.new('RGB',(60,80),'blue')
                with patch('live_evaluation.app.windows.capture_window',return_value=live):
                    app._confirm_transition(before,'a3a4','P',None,'vision')
                    self.await_job(app);app._drain()
                self.assertEqual(observations,[live])
                self.assertEqual(app.controller.position.history,('a3a4P',) if accepted else ())
                self.assertEqual(sum(name=='move_executed' for name,_ in events),int(accepted))

    def test_duplicate_start_does_not_invalidate_pending_session(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app._jobs={'start'};app._generation=7;app.status_var=Var();app.controller=None
        app._start()
        self.assertEqual(app._generation,7)

    def test_recording_start_refreshes_screen_after_delay_or_offline_calibration(self):
        for cached_source in ('expired','offline','missing'):
            with self.subTest(cached_source=cached_source), TemporaryDirectory() as directory:
                app=self.start_app();app.data_root=Path(directory)
                app._image_time=time.monotonic()-30
                if cached_source=='offline':app._image_live=False;app._image_time=None
                if cached_source=='missing':app.image=None;app._image_time=None
                live=Image.new('RGB',(32,32),'blue');detected=[];adapter=Closeable()
                app.detector=SimpleNamespace(detect=lambda image:detected.append(image) or 1.0)
                with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.app.windows.capture_window',return_value=live) as capture, \
                     patch('live_evaluation.app.windows.click_point') as click, \
                     patch('live_evaluation.app.EngineAdapter',return_value=adapter):
                    try:
                        app._start()
                        self.assertIn('start',app._jobs,app.status_var.get())
                        self.await_job(app);app._drain()
                        capture.assert_called_once_with(app.info.hwnd)
                        self.assertEqual(detected,[live])
                        self.assertIsNotNone(app.recorder)
                        self.assertEqual(app.recorder.metadata['viewer'],'unknown')
                        self.assertTrue((app.recorder.directory/'session.json').is_file())
                        self.assertTrue(app.monitoring)
                        self.assertIsNone(app.controller)
                        click.assert_not_called()
                    finally:
                        if app.recorder:app.recorder.close()
                        adapter.close()

    def test_recording_start_accepts_a_board_without_a_preparation_page(self):
        app=self.start_app();live=Image.new('RGB',(32,32),'blue');detected=[]
        app.detector=SimpleNamespace(detect=lambda image:
            detected.append(image) or (1.0 if image is app.image else 0.0))
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=live) as capture, \
             patch('live_evaluation.app.EngineAdapter',return_value=Closeable()) as engine, \
             patch('live_evaluation.app.SessionRecorder') as recorder:
            app._start();self.await_job(app);app._drain()
        self.assertEqual(detected,[live])
        capture.assert_called_once_with(app.info.hwnd)
        engine.assert_called_once();recorder.assert_called_once()
        self.assertIsNotNone(app.recorder)
        self.assertTrue(app.monitoring)
        self.assertEqual(recorder.call_args.args[1]['entry_scene'],'unclassified')

    def test_recording_start_reads_current_window_size_instead_of_requiring_fixed_coordinates(self):
        app=self.start_app();moved=SimpleNamespace(**vars(app.info));moved.left+=1
        with patch('live_evaluation.app.windows.get_window',return_value=moved), \
             patch('live_evaluation.app.windows.capture_window') as capture, \
             patch('live_evaluation.app.EngineAdapter',return_value=Closeable()) as engine, \
             patch('live_evaluation.app.SessionRecorder') as recorder:
            app._start();self.await_job(app);app._drain()
        capture.assert_called_once();engine.assert_called_once();recorder.assert_called_once()
        self.assertEqual(recorder.call_args.args[1]['window']['left'],moved.left)
        self.assertTrue(app.monitoring)

    def test_recording_start_capture_failure_does_not_fall_back_to_cached_ready_screen(self):
        app=self.start_app()
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',side_effect=RuntimeError('窗口被最小化')), \
             patch('live_evaluation.app.EngineAdapter',return_value=Closeable()) as engine, \
             patch('live_evaluation.app.SessionRecorder') as recorder:
            app._start();self.await_job(app);app._drain()
        engine.assert_not_called();recorder.assert_not_called()
        self.assertIsNone(app.recorder)
        self.assertIn('窗口被最小化',app.status_var.get())

    def test_auto_side_session_starts_without_controller_until_side_is_identified(self):
        class Spec:
            id='default'; label='default'
            def fingerprint(self): return {'candidate_id':'default','fingerprint':'frozen'}
        class Recorder:
            metadata={}
            directory=Path('sessions/unknown-side')
            def __init__(self): self.events=[]
            def append(self,*args): self.events.append(args)
            def close(self): pass
        app=EvaluationApp.__new__(EvaluationApp)
        app._jobs=set();app.controller=None;app.info=SimpleNamespace(hwnd=4,left=0,top=0,width=32,height=32)
        app.specs=[Spec()];app._window_items=[object()];app._image_live=True
        app.image=Image.new('RGB',(32,32),'white');app._image_time=__import__('time').monotonic()
        app.detector=SimpleNamespace(detect=lambda _image:1.0);app.candidate_combo=SimpleNamespace(current=lambda:0)
        app.mode_var=Var('auto');app.viewer_var=Var('auto');app.geometry=None;app.project_root=Path('.')
        app.data_root=Path('sessions');app._generation=0;app._cancel=threading.Event();app.initial_verified=False
        app._start_attempted=False;app._ack_deadline=None;app._legal_cache=None;app._observation_signature=None
        app.status_var=Var();app.record_var=Var();app._set_session_controls=lambda _active:None;app._sync=lambda:None
        recorder=Recorder()
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=app.image), \
             patch('live_evaluation.app.EngineAdapter',return_value=Closeable()), \
             patch('live_evaluation.app.SessionRecorder',side_effect=lambda _root, metadata:
                   setattr(recorder,'metadata',metadata) or recorder):
            app._launch=lambda _name,work,done,_kind:done(work())
            app._start()
        self.assertIsNone(app.controller)
        self.assertEqual(app._session_mode,'auto')
        self.assertEqual(app._session_viewer,'unknown')
        self.assertEqual(recorder.metadata['viewer'],'unknown')

    def test_side_identification_creates_controller_only_for_confirmed_detection(self):
        app=self.async_app();app.controller=None;app.recorder=SimpleNamespace(events=[],finished=False,append=lambda *_args:None)
        app.adapter=object();app._session_mode='manual';app._session_candidate_id='default';app._session_viewer='unknown'
        app.viewer_var=Var('auto');app.initial_verified=False;app.monitoring=True;app.status_var=Var();app._sync=lambda:None
        self.assertTrue(hasattr(app,'_apply_viewer_detection'), 'viewer identification flow is missing')
        if not hasattr(app,'_apply_viewer_detection'):
            return
        unknown=SimpleNamespace(viewer=None,confidence=0.5,source='ambiguous',evidence={})
        identified=SimpleNamespace(viewer='b',confidence=0.98,source='clock_side_marker',evidence={'box':[1,2,3,4]})
        app._apply_viewer_detection(unknown,None)
        self.assertIsNone(app.controller)
        app._apply_viewer_detection(identified,None)
        self.assertIsNotNone(app.controller)
        self.assertEqual(app.controller.position.viewer,'b')
        self.assertEqual(app.viewer_var.get(),'b')

    def test_unknown_side_blocks_hints_but_allows_explicit_platform_start(self):
        app=EvaluationApp.__new__(EvaluationApp);app.controller=None;app.adapter=object();app._session_mode='auto'
        app._jobs=set();app._cancel=threading.Event();app.status_var=Var();app.initial_verified=False
        app.info=SimpleNamespace(hwnd=4);app._generation=1;app._start_attempted=False
        app.recorder=SimpleNamespace(finished=False);app.geometry=None
        app.detector=SimpleNamespace(start_point=lambda _frame:(1,1));app._ever_platform_started=False
        launched=[];app._launch=lambda name,*_args:launched.append(name)
        app._start_attempted=False
        app._request_hint()
        app._start_platform()
        self.assertEqual(launched,['platform_start'])
        self.assertTrue(app._start_attempted)

    def pending_side_app(self, result=None):
        app=self.async_app();app.controller=None;app.adapter=Closeable()
        app._session_viewer='unknown';app._session_mode='auto';app._session_candidate_id='default'
        app.info=SimpleNamespace(hwnd=42,left=0,top=0,width=60,height=80)
        app.detector=SimpleNamespace(detect=lambda _:0.0)
        app.viewer_detector=SimpleNamespace(detect=lambda _:result or ViewerDetection(None,0.0,'none',{}))
        app.bank=object();app.initial_verified=False;app._initial_check_pending=False;app._finish_pending=False
        app.specs=[];app._window_items=[]
        app.recorder=SimpleNamespace(events=[],finished=False)
        app.recorder.append=lambda name,payload:app.recorder.events.append({'type':name,'payload':payload})
        app.recorder.save_frame=lambda *_a,**_kw:{'path':'frames/current.png','sha256':'0'*64}
        return app

    def opening_app(self, board):
        from live_evaluation.geometry import BoardGeometry
        from live_evaluation.vision import BoardOrientationDetection
        app=self.pending_side_app();app.viewer_var.set('b')
        app.geometry=BoardGeometry(5,20,55,60,False)
        app.orientation_detector=SimpleNamespace(detect=lambda *_:BoardOrientationDetection(False,.99,{}))
        app.bank=SimpleNamespace(observe=lambda *_:(tuple(board),(1.0,)*90))
        app.adapter=SimpleNamespace(legal_moves=lambda position,**_:['g3g4'])
        app._save_profile=lambda:None;app._legal_cache=None
        app.move_var=Var();app.reveal_var=Var();app.captured_var=Var()
        return app

    def test_late_side_confirmation_synchronizes_observed_first_move(self):
        after=ObservedPosition.initial('b').apply('g3g4',revealed='R')
        for side_source in ('manual','platform'):
            with self.subTest(side_source=side_source):
                app=self.opening_app(after.board);queried=[]
                app.adapter.legal_moves=lambda position:queried.append(position.history) or ['g3g4']
                if side_source=='platform':
                    app.viewer_var.set('auto')
                    app.viewer_detector=SimpleNamespace(detect=lambda _:ViewerDetection('b',.99,'paired_markers',{}))
                with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))), \
                     patch('tkinter.messagebox.askyesno',return_value=True), \
                     patch('live_evaluation.app.windows.click_point') as click:
                    app._verify_initial();self.await_job(app);app._drain()
                self.assertTrue(app.initial_verified,app.status_var.get())
                self.assertEqual(app.controller.position.history,('g3g4R',))
                self.assertEqual(app.controller.position.side_to_move,'b')
                self.assertEqual(app.controller.phase,'waiting_our_turn')
                self.assertEqual(queried,[()])
                self.assertTrue(app.monitoring)
                self.assertNotIn('initial_confirmed',[e['type'] for e in app.recorder.events])
                move=next(e['payload'] for e in app.recorder.events if e['type']=='move_executed')
                self.assertFalse(move['own_move']);self.assertEqual(move['evidence']['source'],'vision')
                click.assert_not_called()

    def test_unrecognized_started_board_keeps_side_and_allows_first_move_entry(self):
        app=self.opening_app(('?',)*90)
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))), \
             patch('tkinter.messagebox.askyesno',return_value=False), \
             patch('tkinter.messagebox.askyesnocancel',return_value=False):
            app._verify_initial();self.await_job(app);app._drain()
        self.assertIsNotNone(app.controller,app.status_var.get())
        self.assertEqual(app.controller.position.viewer,'b')
        self.assertFalse(app.initial_verified)
        self.assertEqual(app.controller.phase,'paused')
        self.assertIn('补录',app.status_var.get())
        app.move_var.set('g3g4');app.reveal_var.set('R')
        with patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))):
            app._confirm_manual();self.await_job(app);app._drain()
        self.assertTrue(app.initial_verified)
        self.assertEqual(app.controller.position.history,('g3g4R',))
        self.assertEqual(app.controller.phase,'paused')
        app._resume()
        self.assertEqual(app.controller.phase,'waiting_our_turn')
        self.assertTrue(app.monitoring)

    def test_manual_viewer_selection_does_not_require_an_unmoved_initial_board(self):
        app=self.pending_side_app();app.viewer_var.set('b')
        self.assertTrue(callable(getattr(app,'_select_viewer',None)))
        app._select_viewer()
        self.assertEqual(app.controller.position.viewer,'b')
        self.assertFalse(app.initial_verified)
        self.assertEqual(app.controller.phase,'paused')
        self.assertEqual(app.recorder.events[0]['type'],'viewer_identified')
        self.assertIn('补录',app.status_var.get())

    def test_side_change_during_opening_check_drops_the_old_confirmation(self):
        app=self.opening_app(ObservedPosition.initial('b').apply('g3g4',revealed='R').board)
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))), \
             patch('tkinter.messagebox.askyesno',return_value=True) as prompt:
            app._verify_initial();self.await_job(app)
            app.viewer_var.set('w');app._drain()
        self.assertFalse(app.initial_verified)
        self.assertIsNone(app.controller)
        prompt.assert_not_called()

    def test_opening_sync_does_not_guess_when_more_than_one_move_is_missing(self):
        board=ObservedPosition.initial('b').apply('g3g4',revealed='R').apply('a6a5',revealed='p').board
        app=self.opening_app(board)
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))), \
             patch('tkinter.messagebox.askyesno') as prompt:
            app._verify_initial();self.await_job(app);app._drain()
        self.assertFalse(app.initial_verified)
        self.assertNotIn('move_executed',[e['type'] for e in app.recorder.events])
        prompt.assert_not_called()

    def test_continuous_monitor_toggle_resumes_a_paused_verified_session(self):
        app=self.async_app();app.initial_verified=True;app._pause();app.loop_var.set(True)
        self.assertTrue(callable(getattr(app,'_toggle_loop',None)))
        app._toggle_loop()
        self.assertTrue(app.monitoring)
        self.assertTrue(app.loop_var.get())
        self.assertEqual(app.controller.phase,'waiting_our_turn')

    def test_continuous_monitor_does_not_request_hints_from_unknown_or_mismatched_board(self):
        for labels in (('?',)*90,ObservedPosition.initial().apply('g3g4',revealed='R').board):
            with self.subTest(labels=labels):
                app=self.async_app();app.initial_verified=True;app.labels=labels
                app.confidence=(1.0,)*90;app._ack_deadline=None;app._auto_hint_after=0
                requested=[];app._request_hint=lambda:requested.append(True)
                app._poll()
                self.assertEqual(requested,[])

    def test_unverified_loop_toggle_keeps_controller_paused(self):
        app=self.async_app();app.initial_verified=False;app._pause();app.loop_var.set(True)
        app._toggle_loop()
        self.assertEqual(app.controller.phase,'paused')
        self.assertFalse(app.loop_var.get())

    def test_already_started_dialog_pauses_an_explicitly_resumed_unverified_controller(self):
        app=self.opening_app(('?',)*90);app._select_viewer();app._resume()
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))), \
             patch('tkinter.messagebox.askyesnocancel',return_value=False):
            app._verify_initial();self.await_job(app);app._drain()
        self.assertEqual(app.controller.phase,'paused')
        self.assertFalse(app.initial_verified)
        self.assertFalse(app.monitoring)

    def test_continuous_hints_wait_for_new_capture_instead_of_cached_matching_board(self):
        app=self.async_app();app.initial_verified=True;app.labels=app.controller.position.board
        app.confidence=(1.0,)*90;app._ack_deadline=None;app._auto_hint_after=0
        app._image_live=True;app._image_time=time.monotonic()-3600
        app.info=SimpleNamespace(hwnd=42);app.capture=lambda:app._jobs.add('capture')
        requested=[];app._request_hint=lambda:requested.append(True)
        app._poll()
        self.assertIn('capture',app._jobs)
        self.assertEqual(requested,[])

    def test_resume_drops_a_capture_queued_while_paused(self):
        app=self.async_app();app._pause();received=[]
        app._launch('capture',lambda:'old paused frame',received.append)
        self.await_job(app);app._resume();app._drain()
        self.assertEqual(received,[])

    def test_resume_waits_for_pending_manual_confirmation(self):
        app=self.opening_app(('?',)*90);app._select_viewer()
        app.move_var.set('g3g4');app.reveal_var.set('R')
        with patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))):
            app._confirm_manual();self.await_job(app);app._resume()
            self.assertEqual(app.controller.phase,'paused')
            self.assertIn('等待',app.status_var.get())
            app._drain()
        self.assertEqual(app.controller.position.history,('g3g4R',))
        self.assertEqual(app.controller.phase,'paused')
        app._resume()
        self.assertEqual(app.controller.phase,'waiting_our_turn')

    def test_resume_preserves_pending_history_and_opening_checks(self):
        for name in ('correct','initial_check'):
            with self.subTest(name=name):
                app=self.async_app();app._pause();received=[]
                app._launch(name,lambda:'authorized update',received.append)
                self.await_job(app);app._resume();app._drain()
                self.assertEqual(app.controller.phase,'paused')
                self.assertEqual(received,['authorized update'])

    def test_clear_matching_capture_restarts_continuous_hints_after_unknown_frame(self):
        app=self.async_app();app.initial_verified=True;app._profile_dimensions=None
        app._last_labels=None;app._stable_count=0;app._auto_hint_after=0
        app.bank=SimpleNamespace(labels=frozenset('.XxKkR'));app._render=lambda:None;app.screen_var=Var()
        app._observation_signature=None;requested=[];app._request_hint=lambda:requested.append(True)
        app._captured((Image.new('RGB',(60,80)),0.0,(('?',)*90,(0.0,)*90)))
        self.assertEqual(requested,[])
        app._captured((Image.new('RGB',(60,80)),0.0,(app.controller.position.board,(1.0,)*90)))
        self.assertEqual(requested,[True])

    def test_capture_explains_missing_templates_instead_of_silently_waiting(self):
        app=self.async_app();app.initial_verified=True;app._profile_dimensions=None
        app._last_labels=None;app._stable_count=0
        app.bank=SimpleNamespace(labels=frozenset());app._render=lambda:None;app.screen_var=Var()
        app._observation_signature=None
        app._captured((Image.new('RGB',(60,80)),0.0,(('?',)*90,(0.0,)*90)))
        self.assertIn('模板',app.status_var.get())
        self.assertIn('90',app.screen_var.get())
        self.assertTrue(app.monitoring)

    def test_first_initial_check_identifies_black_and_confirms_in_one_capture(self):
        app=self.pending_side_app(ViewerDetection('b',.98,'local_side_label',{'box':[1,1,10,10]}))
        live=Image.new('RGB',(60,80),'blue')
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=live) as capture, \
             patch('tkinter.messagebox.askyesno',return_value=True):
            app._verify_initial();self.await_job(app);app._drain()
        self.assertEqual(capture.call_count,1)
        self.assertTrue(app.initial_verified)
        self.assertEqual(app.controller.position.viewer,'b')
        self.assertEqual(app.controller.phase,'waiting_opponent')
        self.assertEqual([e['type'] for e in app.recorder.events].count('viewer_identified'),1)

    def test_missing_marker_and_manual_choice_require_initial_confirmation(self):
        app=self.pending_side_app();app.viewer_var.set('b');app._session_mode='manual'
        live=Image.new('RGB',(60,80),'blue')
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=live), \
             patch('tkinter.messagebox.askyesno',return_value=True):
            app._verify_initial();self.await_job(app);app._drain()
        self.assertTrue(app.initial_verified)
        self.assertEqual(app.controller.position.viewer,'b')
        event=next(e for e in app.recorder.events if e['type']=='viewer_identified')
        self.assertEqual(event['payload']['source'],'manual')

    def test_missing_marker_keeps_side_unknown_and_blocks_execution(self):
        app=self.pending_side_app();app.viewer_var.set('auto')
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))), \
             patch('tkinter.messagebox.askyesno') as confirm:
            app._verify_initial();self.await_job(app);app._drain()
        confirm.assert_not_called()
        self.assertIsNone(app.controller)
        self.assertFalse(app.initial_verified)
        self.assertFalse(app.monitoring)
        app._request_hint();app._execute()
        self.assertEqual(app._jobs,set())

    def test_pending_side_session_cannot_be_replaced(self):
        app=self.pending_side_app()
        app._start()
        self.assertIsNotNone(app.recorder)
        self.assertEqual(app._generation,1)
        self.assertIn('尚未结束',app.status_var.get())

    def test_pending_side_can_resume_monitoring_without_controller(self):
        app=self.pending_side_app()
        old_cancel=app._cancel
        app._pause();app._resume()
        self.assertIsNone(app.controller)
        self.assertTrue(app.monitoring)
        self.assertIsNot(old_cancel,app._cancel)
        self.assertTrue(old_cancel.is_set())
        self.assertFalse(app._cancel.is_set())

    def test_loading_frame_does_not_stop_waiting_for_later_side_markers(self):
        import time
        app=self.pending_side_app();app._viewer_wait_until=time.monotonic()+30
        app._profile_dimensions=None;app._render=lambda:None;app.screen_var=Var()
        app._observation_signature=None
        app._captured((Image.new('RGB',(60,80)),0.0,None))
        self.assertIsNone(app.controller)
        self.assertTrue(app.monitoring)
        self.assertFalse(app._cancel.is_set())

    def test_preparation_frame_keeps_side_wait_window_available_for_later_start(self):
        import time
        app=self.pending_side_app();app._viewer_wait_until=0
        app._profile_dimensions=None;app._render=lambda:None;app.screen_var=Var()
        app._observation_signature=None
        app._captured((Image.new('RGB',(60,80)),1.0,None))
        self.assertGreater(app._viewer_wait_until,time.monotonic()+25)
        self.assertTrue(app.monitoring)

    def test_changed_capture_size_invalidates_custom_side_marker_coordinates(self):
        import time
        from live_evaluation.geometry import BoardGeometry
        for geometry in (BoardGeometry(5,20,55,60),None):
            with self.subTest(geometry=geometry):
                app=self.pending_side_app(ViewerDetection('b',1.0,'old_profile_marker',{'box':[1,1,4,4]}))
                app.geometry=geometry;app._profile_dimensions=(60,80)
                app._viewer_wait_until=time.monotonic()+30
                app.geometry_var=Var();app.screen_var=Var();app._render=lambda:None
                app._observation_signature=None;app._launch=lambda *_args:None
                app._captured((Image.new('RGB',(61,80)),0.0,None))
                self.assertIsNone(app.controller)
                self.assertIsNone(app.geometry)

    def test_initial_confirmation_uses_independently_detected_board_orientation(self):
        from live_evaluation.geometry import BoardGeometry
        from live_evaluation.vision import BoardOrientationDetection
        app=self.pending_side_app(ViewerDetection('b',.99,'local_side_label',{'box':[1,1,4,4]}))
        app.geometry=BoardGeometry(5,20,55,60,True)
        app.orientation_detector=SimpleNamespace(detect=lambda *_args:BoardOrientationDetection(False,.99,{}))
        app.red_bottom=Var(True);app.geometry_var=Var();app._save_profile=lambda:None
        orientations=[]
        app.bank=SimpleNamespace(observe=lambda _frame,geometry:
            (orientations.append(geometry.red_bottom) or (('?',)*90,(0.0,)*90)))
        live=Image.new('RGB',(60,80))
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=live), \
             patch('tkinter.messagebox.askyesnocancel',return_value=True):
            app._verify_initial();self.await_job(app);app._drain()
        self.assertEqual(orientations,[False])
        self.assertFalse(app.geometry.red_bottom)
        self.assertFalse(app.red_bottom.get())
        self.assertEqual(app.controller.position.viewer,'b')

    def test_initial_confirmation_rejects_unverified_viewer_or_orientation(self):
        from live_evaluation.geometry import BoardGeometry
        for side,confidence,red_bottom,orientation_confidence in (
            (ViewerDetection('b',.4,'weak_marker',{}),None,True,.99),
            (ViewerDetection('b',.99,'paired_markers',{}),None,True,0.0),
        ):
            with self.subTest(side=side,orientation_confidence=orientation_confidence):
                app=self.pending_side_app(side)
                app.geometry=BoardGeometry(5,20,55,60,red_bottom)
                app.orientation_detector=SimpleNamespace(detect=lambda *_args,c=orientation_confidence:
                    __import__('live_evaluation.vision',fromlist=['BoardOrientationDetection'])
                    .BoardOrientationDetection(None if c<.90 else red_bottom,c,{}))
                app.bank=SimpleNamespace(observe=lambda *_:(None,None))
                app._save_profile=lambda:None;app.red_bottom=Var(red_bottom);app.geometry_var=Var()
                with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))), \
                     patch('tkinter.messagebox.askyesno',return_value=True) as prompt:
                    app._verify_initial();self.await_job(app);app._drain()
                self.assertFalse(app.initial_verified)
                self.assertIsNone(app.controller)
                prompt.assert_not_called()

    def test_pending_side_can_finish_with_unknown_result(self):
        import tempfile
        from live_evaluation.recording import SessionRecorder, read_session
        with tempfile.TemporaryDirectory() as directory:
            app=self.pending_side_app();app.info=None;app.outcome_var.set('未知')
            app.recorder=SessionRecorder(Path(directory),{'viewer':'unknown'},'pending')
            app._launch=lambda _n,work,done,_k:done(work())
            try:
                app._finish()
                self.assertTrue(app.recorder.finished)
                state=read_session(app.recorder.directory)
                self.assertEqual(state['viewer'],'unknown')
                self.assertEqual(state['platform_outcome'],'unknown')
            finally:
                app.recorder.close()

    def test_pending_side_pause_and_resume_are_durable(self):
        import tempfile
        from live_evaluation.recording import SessionRecorder, read_session
        with tempfile.TemporaryDirectory() as directory:
            app=self.pending_side_app()
            app.recorder=SessionRecorder(Path(directory),{'viewer':'unknown'},'paused-side')
            try:
                app._pause()
                self.assertEqual(read_session(app.recorder.directory)['session_status'],'paused')
                app._resume()
                self.assertEqual(read_session(app.recorder.directory)['session_status'],'running')
            finally:
                app.recorder.close()

    def test_pending_side_capture_failure_persists_pause(self):
        import tempfile
        from live_evaluation.recording import SessionRecorder, read_session
        with tempfile.TemporaryDirectory() as directory:
            app=self.pending_side_app()
            app.recorder=SessionRecorder(Path(directory),{'viewer':'unknown'},'failed-side')
            try:
                app._error(RuntimeError('Window obscured'),'recognition')
                state=read_session(app.recorder.directory)
                self.assertEqual(state['session_status'],'paused')
                self.assertEqual(state['failure_kinds'],['recognition'])
            finally:
                app.recorder.close()

    def test_restore_uses_identification_event_and_preserves_unknown_sessions(self):
        for viewer in ('b','unknown'):
            with self.subTest(viewer=viewer):
                app=self.async_app();app.controller=None
                app.info=SimpleNamespace(hwnd=42);app.data_root=Path('sessions');app.project_root=Path('.')
                app.mode_var=Var('manual');app.viewer_var=Var('auto');app.record_var=Var()
                app.candidate_combo=SimpleNamespace(current=lambda _index:None)
                app.specs=[SimpleNamespace(id='default',fingerprint=lambda:{'fingerprint':'frozen'})]
                events=[] if viewer=='unknown' else [{'type':'viewer_identified','payload':{'viewer':viewer}}]
                recorder=SimpleNamespace(metadata={'candidate':{'candidate_id':'default','fingerprint':'frozen'},
                    'mode':'auto','viewer':'unknown'},events=events,directory=Path('sessions/restored'),
                    append=lambda *_:None,close=lambda:None)
                app._launch=lambda _name,work,done,_kind:done(work())
                with patch('tkinter.filedialog.askdirectory',return_value='sessions/restored'), \
                     patch('live_evaluation.app.SessionRecorder.resume',return_value=recorder), \
                     patch('live_evaluation.app.EngineAdapter',return_value=Closeable()):
                    app._restore()
                self.assertFalse(app.monitoring)
                self.assertEqual(app._session_viewer,viewer)
                self.assertEqual(app.controller.position.viewer if app.controller else 'unknown',viewer)

    def test_initial_side_detection_result_is_current_without_controller(self):
        app=self.async_app();app.controller=None;app.info=object();app.geometry=None
        app._session_viewer='unknown';app._session_mode='manual';app._session_candidate_id='default'
        app._screen_generation=0;app._action_generation=0
        received=[]
        app._launch('initial_check',lambda:'fresh frame',received.append)
        self.await_job(app);app._drain()
        self.assertEqual(received,['fresh frame'])

    def test_stale_session_result_closes_recorder_and_engine(self):
        engine,recorder=Closeable(),Closeable()
        dispose_async_session((engine,recorder,'manual','w','default'))
        self.assertTrue(engine.closed)
        self.assertTrue(recorder.closed)

    def test_offline_image_cannot_be_written_as_platform_evidence(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app.recorder=SimpleNamespace(save_frame=lambda *_a,**_k: (_ for _ in ()).throw(AssertionError('offline evidence')))
        app.image=object();app._image_live=False
        self.assertIsNone(app._save_evidence('initial'))

    def test_finished_session_cannot_start_platform_match(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app.controller=SimpleNamespace(mode='auto',phase='finished')
        app.initial_verified=False;app.status_var=Var();app._jobs=set()
        app._start_platform()
        self.assertIn('结束',app.status_var.get())

    def test_capture_result_with_old_geometry_is_dropped(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app.info=SimpleNamespace(hwnd=2);app.geometry='new';app._jobs=set();app._closing=False
        app._screen_generation='calibration-new';app.accepted=[]
        app.status_var=Var()
        callbacks=[]
        app._launch=lambda name,work,done,kind:callbacks.append(done)
        app._accept_capture_for_context(SimpleNamespace(hwnd=2),object(),'calibration-old',object(),app.accepted.append)
        app._accept_capture_for_context(SimpleNamespace(hwnd=3),app.info,'calibration-old',object(),app.accepted.append)
        app._accept_capture_for_context(SimpleNamespace(hwnd=2),app.info,'calibration-old',object(),app.accepted.append)
        self.assertEqual(app.accepted,[])

    def test_profile_identity_uses_client_dimensions_without_names(self):
        first=EvaluationApp.profile_identity(SimpleNamespace(title='Game - player secret',width=700,height=900))
        same=EvaluationApp.profile_identity(SimpleNamespace(title='game - player secret',width=700,height=900))
        different_title=EvaluationApp.profile_identity(SimpleNamespace(title='Other app',width=700,height=900))
        changed=EvaluationApp.profile_identity(SimpleNamespace(title='Game - player secret',width=701,height=900))
        self.assertEqual(first,same)
        self.assertEqual(first,different_title)
        self.assertNotEqual(first,changed)
        self.assertNotIn('secret',first)

    def test_window_metadata_never_persists_hwnd_or_player_title(self):
        metadata=EvaluationApp.safe_window_metadata(SimpleNamespace(title='Player Name',hwnd=123,left=-1,top=0,width=600,height=800))
        self.assertNotIn('Player Name',str(metadata))
        self.assertNotIn('hwnd',metadata)

    def test_initial_evidence_uses_a_fresh_desktop_capture_not_cached_image(self):
        class Sink:
            def __init__(self):self.events=[]
            def append(self,name,payload):self.events.append((name,payload))
            def save_frame(self,image,label):self.frame=image;return {'path':'frames/live.png','sha256':'0'*64}
        app=EvaluationApp.__new__(EvaluationApp)
        sink=Sink();controller=LiveController(ObservedPosition.initial(),'default','manual',sink)
        live=Image.new('RGB',(60,80),'blue');offline=Image.new('RGB',(60,80),'red')
        app.controller=controller;app.recorder=sink;app.info=SimpleNamespace(hwnd=42,left=0,top=0,width=60,height=80)
        app.geometry=None;app.bank=SimpleNamespace(observe=lambda *_:(('?',)*90,(0.0,)*90))
        app.detector=SimpleNamespace(detect=lambda _image:0.0)
        app.image=offline;app._image_live=False;app._image_time=None
        app.initial_verified=False;app.monitoring=False;app._initial_check_pending=False;app._jobs=set()
        app.status_var=Var();app.root=object();app._sync=lambda:None
        app._launch=lambda _n,work,done,_k:done(work())
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=live), \
             patch('tkinter.messagebox.askyesno',return_value=True):
            app._verify_initial()
        self.assertEqual(sink.frame.getpixel((10,10)),(0,0,255))
        self.assertTrue(app.initial_verified)
        self.assertIn('initial_confirmed',[event[0] for event in sink.events])

    def test_uncertain_auto_action_cannot_be_resumed_or_requested_again(self):
        app=EvaluationApp.__new__(EvaluationApp)
        controller=LiveController(ObservedPosition.initial(),'default','auto')
        controller.restore_attempts([{'type':'execution_started','payload':{'position_hash':controller.position.position_hash}}])
        app.controller=controller;app.monitoring=False;app.status_var=Var()
        app._sync=lambda:None
        app._resume()
        self.assertEqual(controller.phase,'paused')
        self.assertTrue(controller.requires_reconciliation)
        self.assertIn('校正',app.status_var.get())

    def test_unknown_finish_saves_new_capture_and_never_sets_draw(self):
        class Sink:
            def __init__(self):self.frame=None;self.closed=False;self.finish_args=None
            def save_frame(self,image,label):self.frame=image.copy();return {'path':'frames/result.png','sha256':'0'*64}
            def finish(self,**kwargs):self.finish_args=kwargs
            def close(self):self.closed=True
        app=EvaluationApp.__new__(EvaluationApp)
        sink=Sink();controller=LiveController(ObservedPosition.initial(),'default','manual',sink)
        live=Image.new('RGB',(60,80),'blue')
        app.controller=controller;app.recorder=sink;app.info=SimpleNamespace(hwnd=42)
        app.adapter=None;app._finish_pending=False;app._jobs=set();app._cancel=__import__('threading').Event()
        app.monitoring=True;app.loop_var=Var(True);app.outcome_var=Var('未知');app.status_var=Var()
        app._generation=3;app._launch=lambda _n,work,done,_k:done(work())
        app._set_session_controls=lambda _active:None;app._sync=lambda:None
        with patch('live_evaluation.app.windows.capture_window',return_value=live):app._finish()
        self.assertEqual(sink.finish_args['outcome'],'unknown')
        self.assertNotEqual(sink.finish_args['outcome'],'draw')
        self.assertEqual(sink.frame.getpixel((10,10)),(0,0,255))
        self.assertTrue(sink.closed)
        self.assertEqual(controller.phase,'finished')

    def test_canceling_result_confirmation_keeps_live_session_active(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app.controller=LiveController(ObservedPosition.initial(),'default','manual')
        app.recorder=object();app._finish_pending=False;app._jobs=set()
        app._cancel=__import__('threading').Event();app.monitoring=True;app.loop_var=Var(True)
        app.outcome_var=Var('胜');app.status_var=Var();app.root=object()
        app.info=None
        app._generation=1;app._launch=lambda *_:(_ for _ in ()).throw(AssertionError('must remain active'))
        with patch('tkinter.messagebox.askyesno',return_value=False):app._finish()
        self.assertFalse(app._cancel.is_set())
        self.assertTrue(app.monitoring)
        self.assertFalse(app._finish_pending)

    def test_result_dialog_suspends_automatic_loop_before_confirmation(self):
        app=self.async_app();app.recorder=object()
        app._finish_pending=False;app.initial_verified=True
        app._ack_deadline=None;app._auto_hint_after=0;app.outcome_var.set('胜')
        requests=[];app._request_hint=lambda:requests.append('automatic hint')
        def cancel_dialog(*_args,**_kwargs):
            app._poll()  # Tk continues processing timers inside messagebox.
            return False
        with patch('tkinter.messagebox.askyesno',side_effect=cancel_dialog):
            app._finish()
        self.assertEqual(requests,[])
        self.assertFalse(app._finish_pending)
        self.assertTrue(app.monitoring)
        self.assertTrue(app.loop_var.get())

    def test_initial_dialog_cannot_undo_pause_during_confirmation(self):
        app=self.async_app();events=[]
        app.recorder=SimpleNamespace(append=lambda name,payload:events.append(name),
            save_frame=lambda *_a,**_k:{'path':'frames/initial.png','sha256':'0'*64})
        app.controller.recorder=app.recorder
        app.info=SimpleNamespace(hwnd=42,left=0,top=0,width=60,height=80)
        app.bank=object();app.detector=SimpleNamespace(detect=lambda _:0.0)
        app._initial_check_pending=False;app.initial_verified=False
        app._launch=lambda _name,work,done,_kind:done(work())
        def pause_dialog(*_args,**_kwargs):
            app._pause()
            return True
        with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
             patch('live_evaluation.app.windows.capture_window',return_value=Image.new('RGB',(60,80))), \
             patch('tkinter.messagebox.askyesno',side_effect=pause_dialog):
            app._verify_initial()
        self.assertNotIn('initial_confirmed',events)
        self.assertFalse(app.initial_verified)
        self.assertFalse(app.monitoring)
        self.assertEqual(app.controller.phase,'paused')

    def test_pause_stops_monitoring_until_explicit_resume(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app.controller=LiveController(ObservedPosition.initial(),'default','manual')
        app.monitoring=True;app.loop_var=Var(True);app._cancel=__import__('threading').Event()
        app.status_var=Var();app._sync=lambda:None
        app._pause()
        self.assertFalse(app.monitoring)
        self.assertTrue(app._cancel.is_set())
        app._resume()
        self.assertTrue(app.monitoring)
        self.assertEqual(app.controller.phase,'waiting_our_turn')

    def test_confirmed_move_is_checked_against_pre_move_legal_set(self):
        class Sink:
            def __init__(self):self.events=[]
            def append(self,name,payload):self.events.append((name,payload))
        class Adapter:
            def __init__(self,expected):self.expected=expected;self.queried=[]
            def legal_moves(self,position):
                self.queried.append(position.position_hash)
                return ['a3a4'] if position.position_hash==self.expected else []
        app=EvaluationApp.__new__(EvaluationApp)
        sink=Sink();before=ObservedPosition.initial()
        app.controller=LiveController(before,'default','manual',sink)
        app.recorder=sink;app.adapter=Adapter(before.position_hash);app.info=None;app.geometry=None
        app._image_live=False
        app._generation=1;app._jobs=set();app._ack_deadline=None;app._legal_cache=None
        app._last_labels=None;app._stable_count=0;app._sync=lambda:None
        app.status_var=Var();app.move_var=Var();app.reveal_var=Var();app.captured_var=Var()
        app._launch=lambda _n,work,done,_k:done(work())
        after=before.apply('a3a4',revealed='P')
        app._confirm_transition(before,'a3a4','P',None,'human')
        self.assertEqual(app.adapter.queried,[before.position_hash])
        self.assertEqual(app.controller.position.history,('a3a4P',))

    def test_confirm_transition_queries_legal_moves_from_position_before_move(self):
        class Sink:
            def __init__(self):self.events=[]
            def append(self,name,payload):self.events.append((name,payload))
        class Adapter:
            def __init__(self):self.positions=[]
            def legal_moves(self,position):
                self.positions.append(position.position_hash)
                return ['a3a4']
        before=ObservedPosition.initial();after=before.apply('a3a4',revealed='P')
        app=EvaluationApp.__new__(EvaluationApp);sink=Sink();adapter=Adapter()
        app.controller=LiveController(before,'default','manual',sink);app.recorder=sink;app.adapter=adapter
        app.info=None;app.geometry=None;app._generation=1;app._jobs=set();app._cancel=threading.Event()
        app._ack_deadline=None;app._legal_cache=None;app.status_var=Var();app.move_var=Var();app.reveal_var=Var();app.captured_var=Var();app._sync=lambda:None
        app._image_live=False
        app._launch=lambda _name,work,done,_kind:done(work())
        app._confirm_transition(before,'a3a4','P',None,'human')
        self.assertEqual(adapter.positions,[before.position_hash])

    def test_request_hint_does_not_repeat_same_position_after_suggestion_exists(self):
        app=self.async_app()
        from live_evaluation.contracts import MoveSuggestion
        app.adapter=SimpleNamespace(suggest=lambda *_args,**_kwargs:MoveSuggestion(
            'a3a4',app.controller.position.position_hash,'default',elapsed_ms=1.0,
            info={'legal_moves':['a3a4']}))
        app.initial_verified=True;app.info=None;app.status_var=Var();app.move_var=Var();app._finish_pending=False
        app.recorder=SimpleNamespace(append=lambda *_args:None)
        app._launch=lambda _name,work,done,_kind:done(work())
        app._request_hint()
        app._request_hint()
        self.assertEqual(app.controller.suggestion.move,'a3a4')

    def test_request_hint_requires_reconciliation_after_unconfirmed_observation(self):
        app=self.async_app()
        app.controller.restore_attempts([{'type':'execution_started',
            'payload':{'position_hash':app.controller.position.position_hash}}])
        app.adapter=object();app.initial_verified=True;app.status_var=Var();app._finish_pending=False
        app._request_hint()
        self.assertIn('确认',app.status_var.get())

    def test_request_hint_does_not_call_engine_during_opponent_turn(self):
        app=self.async_app();requested=[]
        app.controller=LiveController(ObservedPosition.initial('b'),'default','manual')
        app.adapter=SimpleNamespace(suggest=lambda *_args,**_kwargs:requested.append(True))
        app.initial_verified=True;app.status_var=Var();app._finish_pending=False
        app._request_hint()
        self.assertEqual(requested,[])
        self.assertIn('不是可请求',app.status_var.get())

    def test_opponent_capture_hint_uses_selected_piece_viewer_orientation(self):
        from live_evaluation.geometry import BoardGeometry
        app=EvaluationApp.__new__(EvaluationApp)
        app.geometry=BoardGeometry(0,0,800,900,red_bottom=False);app._image_transform=(1.0,0,0)
        app.canvas=SimpleNamespace(winfo_width=lambda:800,winfo_height=lambda:900,
            create_line=lambda *args,**kwargs:args)
        app.image=Image.new('RGB',(800,900));app._photo=None
        source=app.geometry.point('c9');target=app.geometry.point('c7')
        self.assertLess(target[1],source[1])
        self.assertEqual(app.geometry.square_at(*source),'c9')
        self.assertEqual(app.geometry.square_at(*target),'c7')

    def test_red_opponent_move_confirmation_updates_black_view_before_hint(self):
        app=self.async_app();before=ObservedPosition.initial('b');events=[]
        app.controller=LiveController(before,'default','manual',SimpleNamespace(
            append=lambda name,payload:events.append((name,payload))))
        app.recorder=app.controller.recorder;app.adapter=SimpleNamespace(legal_moves=lambda position:
            ['a3a4'] if position.position_hash==before.position_hash else [])
        app.info=None;app.geometry=None;app._image_live=False;app._generation=1;app._jobs=set()
        app._ack_deadline=None;app._legal_cache=None;app._last_labels=None;app._stable_count=0
        app.status_var=Var();app.move_var=Var();app.reveal_var=Var();app.captured_var=Var();app._sync=lambda:None
        app._launch=lambda _name,work,done,_kind:done(work())
        app._confirm_transition(before,'a3a4','P',None,'human')
        self.assertEqual(app.controller.position.history,('a3a4P',))
        self.assertEqual((app.controller.position.viewer,app.controller.position.side_to_move),('b','b'))
        self.assertNotEqual(app.controller.position.position_hash,before.position_hash)

    def test_manual_confirmation_records_opponent_move_without_enabling_hint(self):
        app=self.async_app();before=ObservedPosition.initial('b');events=[]
        app.controller=LiveController(before,'default','manual',SimpleNamespace(
            append=lambda name,payload:events.append((name,payload))))
        app.recorder=app.controller.recorder
        app.adapter=SimpleNamespace(legal_moves=lambda position:['a3a4'])
        app.info=None;app.geometry=None;app._image_live=False;app._generation=1;app._jobs=set()
        app._ack_deadline=None;app._legal_cache=None;app._last_labels=None;app._stable_count=0
        app.initial_verified=True;app._finish_pending=False;app.status_var=Var()
        app.move_var=Var('a3a4');app.reveal_var=Var('P');app.captured_var=Var()
        app._sync=lambda:None
        app._launch=lambda _name,work,done,_kind:done(work())
        app._save_evidence=lambda label,frame=None,geometry=None:{'path':'frames/board.png'}

        app._confirm_manual()

        self.assertEqual(app.controller.position.history,('a3a4P',))
        self.assertEqual(app.controller.phase,'waiting_our_turn')
        move=next(payload for name,payload in events if name=='move_executed')
        self.assertFalse(move['own_move'])

    def test_diagnostic_trace_captures_board_and_turn_context_periodically(self):
        class Sink:
            def __init__(self):self.events=[];self.saved=[]
            def append(self,name,payload):self.events.append((name,payload))
            def save_frame(self,image,label):
                self.saved.append((image.size,label))
                return {'path':'frames/trace.png','sha256':'0'*64}
        app=self.async_app();sink=Sink()
        app.recorder=sink;app.controller.recorder=sink;app.controller.position=ObservedPosition.initial('b')
        app.controller.phase='waiting_opponent';app.controller.suggestion=None;app.initial_verified=True
        app.initial_verified=True
        app.initial_verified=True
        app.initial_verified=True
        app.initial_verified=True
        app.diagnostic_trace_var=Var(True);app._last_diagnostic_at=0
        app._profile_dimensions=None;app.screen_var=Var();app._render=lambda:None
        app._observation_signature=None;app._observation_candidate=None;app._jobs=set();app._last_labels=None;app._stable_count=0
        app._last_labels=None;app._stable_count=0
        app._last_labels=None;app._stable_count=0
        app._last_diagnostic_at=0;app.diagnostic_trace_var=Var(True)
        app.initial_verified=True
        labels=app.controller.position.board;confidence=(.95,)*90
        app.bank=SimpleNamespace(observe=lambda *_:(labels,confidence));app.geometry=None
        app.detector=SimpleNamespace(detect=lambda _:0.0);app._sync=lambda:None
        app._launch=lambda _name,work,done,_kind:done(work())
        app._save_evidence=lambda label,frame=None,geometry=None:{'path':'frames/board.png','sha256':'1'*64}
        app._captured((Image.new('RGB',(60,80),'white'),0.0,(labels,confidence)))
        event=next(payload for name,payload in sink.events if name=='diagnostic_trace')
        self.assertEqual(event['viewer'],'b')
        self.assertEqual(event['side_to_move'],'w')
        self.assertEqual(event['controller_phase'],'waiting_opponent')
        self.assertEqual(event['position_hash'],app.controller.position.position_hash)
        self.assertEqual(event['recognized_board'],''.join(labels))
        self.assertEqual(event['evidence']['path'],'frames/board.png')

    def test_diagnostic_trace_captures_board_and_turn_context_periodically(self):
        class Sink:
            def __init__(self):self.events=[];self.saved=[]
            def append(self,name,payload):self.events.append((name,payload))
            def save_frame(self,image,label):
                self.saved.append((image.size,label))
                return {'path':'frames/trace.png','sha256':'0'*64}
        app=self.async_app();sink=Sink();before=app.controller.position
        app.recorder=sink;app.controller.recorder=sink;app.controller.position=ObservedPosition.initial('b')
        app.controller.phase='waiting_opponent';app.controller.suggestion=None
        app.initial_verified=True
        app.diagnostic_trace_var=Var(True);app._last_diagnostic_at=0
        app._profile_dimensions=None;app.screen_var=Var();app._render=lambda:None
        app._observation_signature=None;app._observation_candidate=None;app._jobs=set();app._last_labels=None;app._stable_count=0
        labels=app.controller.position.board;confidence=(.95,)*90
        app.bank=SimpleNamespace(observe=lambda *_:(labels,confidence));app.geometry=None
        app.detector=SimpleNamespace(detect=lambda _:0.0)
        app._sync=lambda:None
        app._launch=lambda _name,work,done,_kind:done(work())
        app._save_evidence=lambda label,frame=None,geometry=None:{'path':'frames/board.png','sha256':'1'*64}
        app._captured((Image.new('RGB',(60,80),'white'),0.0,(labels,confidence)))
        event=next(payload for name,payload in sink.events if name=='diagnostic_trace')
        self.assertEqual(event['viewer'],'b')
        self.assertEqual(event['side_to_move'],'w')
        self.assertEqual(event['controller_phase'],'waiting_opponent')
        self.assertEqual(event['position_hash'],app.controller.position.position_hash)
        self.assertEqual(event['recognized_board'],''.join(labels))
        self.assertEqual(event['evidence']['path'],'frames/board.png')

    def test_request_hint_requires_waiting_our_turn_phase(self):
        app=self.async_app();requested=[]
        app.controller.phase='suggestion_ready';app.adapter=SimpleNamespace(
            suggest=lambda *_args,**_kwargs:requested.append(True))
        app.initial_verified=True;app.status_var=Var();app._finish_pending=False
        app._request_hint()
        self.assertEqual(requested,[])
        self.assertIn('不是可请求',app.status_var.get())

    def test_hint_button_is_disabled_during_opponent_turn_and_after_suggestion(self):
        app=self.async_app();states=[]
        app.controller.position=ObservedPosition.initial('b');app.controller.phase='waiting_opponent'
        app.hint_button=SimpleNamespace(configure=lambda **kwargs:states.append(kwargs['state']))
        app.initial_verified=True;app._session_is_active=lambda:True
        app.recorder=object()
        app.phase_var=Var();app.hint_var=Var();app.history_text=SimpleNamespace(
            delete=lambda *_:None,insert=lambda *_:None)
        app._render=lambda:None
        app._history_display=None;app._jobs=set()
        app._sync=EvaluationApp._sync.__get__(app)
        app._sync()
        self.assertEqual(states[-1],'disabled')
        app.controller.position=ObservedPosition.initial();app.controller.phase='waiting_our_turn'
        app._sync();self.assertEqual(states[-1],'normal')
        app.controller.suggestion=SimpleNamespace(move='a3a4',elapsed_ms=1)
        app.controller.phase='suggestion_ready';app._sync()
        self.assertEqual(states[-1],'disabled')

    def test_confirm_initial_cannot_reset_same_position_or_repeat_recommendations(self):
        app=self.async_app();app.initial_verified=True;app.status_var=Var();app.info=object()
        launched=[];app._launch=lambda name,*_args:launched.append(name)
        app._verify_initial()
        self.assertEqual(launched,[])
        self.assertIn('已确认',app.status_var.get())

    def test_rule_adjudication_stops_and_prompts_without_forging_platform_result(self):
        class Sink:
            def __init__(self):self.events=[]
            def append(self,name,payload):self.events.append((name,payload))
        app=EvaluationApp.__new__(EvaluationApp);sink=Sink()
        app.controller=LiveController(ObservedPosition.initial(),'default','auto',sink)
        app.recorder=sink;app.monitoring=True;app.loop_var=Var(True);app._cancel=__import__('threading').Event()
        app.outcome_var=Var('未知');app.status_var=Var();app._sync=lambda:None
        app._handle_terminal_position(EngineTerminalPosition('draw','b',['a6a5']))
        self.assertFalse(app.monitoring);self.assertFalse(app.loop_var.get())
        self.assertTrue(app._cancel.is_set())
        self.assertEqual(app.outcome_var.get(),'和')
        self.assertEqual(app.controller.phase,'paused')
        self.assertEqual(sink.events[-1][0],'rule_adjudication')
        self.assertNotIn('outcome_confirmed',[name for name,_ in sink.events])

    def test_terminal_suggestion_is_relative_to_black_viewer(self):
        app=EvaluationApp.__new__(EvaluationApp)
        app.controller=LiveController(ObservedPosition.initial('b'),'default','auto')
        app.recorder=None;app.monitoring=True;app.loop_var=Var(True)
        app._cancel=__import__('threading').Event();app.outcome_var=Var('未知');app.status_var=Var();app._sync=lambda:None
        app._handle_terminal_position(EngineTerminalPosition('stm_loss','b',['a6a5']))
        self.assertEqual(app.outcome_var.get(),'负')


if __name__=='__main__':unittest.main()
