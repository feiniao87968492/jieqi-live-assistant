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
from live_evaluation.geometry import BoardGeometry
from live_evaluation.recognition import ScreenObservation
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
        app.viewer_var=Var('auto')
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
        app.mode_var=Var('auto');app.project_root=Path('.')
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

    def test_pause_drops_pending_recognition_and_move_confirmations(self):
        for name in ('recognize','assist_sync','confirm'):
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
                app.info=SimpleNamespace(hwnd=42,left=0,top=0,width=60,height=80)
                app.geometry=BoardGeometry(5,10,53,64)
                observation=ScreenObservation('board',app.geometry,labels,confidence)
                app.recognizer=SimpleNamespace(observe=Mock(return_value=observation))
                app._save_evidence=Mock(return_value={'path':'frames/current.png','sha256':'0'*64})
                live=Image.new('RGB',(60,80),'blue')
                with patch('live_evaluation.app.windows.get_window',return_value=app.info), \
                     patch('live_evaluation.app.windows.capture_window',return_value=live):
                    app._confirm_transition(before,'a3a4','P',None,'vision')
                    self.await_job(app);app._drain()
                app.recognizer.observe.assert_called_once_with(live,geometry=app.geometry,allow_vlm=False)
                self.assertEqual(app._save_evidence.called,accepted)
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
        app._ack_deadline=None;app._legal_cache=None;app._observation_signature=None
        app.status_var=Var();app._set_session_controls=lambda _active:None;app._sync=lambda:None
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
        unknown=SimpleNamespace(viewer=None,confidence=0.5,source='ambiguous',evidence={})
        identified=SimpleNamespace(viewer='b',confidence=0.98,source='clock_side_marker',evidence={'box':[1,2,3,4]})
        app._apply_viewer_detection(unknown,None)
        self.assertIsNone(app.controller)
        app._apply_viewer_detection(identified,None)
        self.assertIsNotNone(app.controller)
        self.assertEqual(app.controller.position.viewer,'b')
        self.assertEqual(app.viewer_var.get(),'b')

    def test_unknown_side_blocks_controller_hints_and_execution(self):
        app=self.pending_side_app()
        app._launch=Mock()
        app._request_hint()
        self.assertIn('确认阵营',app.status_var.get())
        app._execute()
        app._launch.assert_not_called()
        self.assertIsNone(app.controller)

    def pending_side_app(self):
        app=self.async_app();app.controller=None;app.adapter=Closeable()
        app._session_viewer='unknown';app._session_mode='auto';app._session_candidate_id='default'
        app.info=SimpleNamespace(hwnd=42,left=0,top=0,width=60,height=80)
        app.initial_verified=False;app._finish_pending=False
        app.screen_var=Var();app._persist_recognition=Mock()
        app.recognizer=SimpleNamespace(observe=Mock());app.capture=Mock()
        app.specs=[];app._window_items=[]
        app.recorder=SimpleNamespace(events=[],finished=False)
        app.recorder.append=lambda name,payload:app.recorder.events.append({'type':name,'payload':payload})
        app.recorder.save_frame=lambda *_a,**_kw:{'path':'frames/current.png','sha256':'0'*64}
        return app

    def test_manual_viewer_selection_does_not_require_an_unmoved_initial_board(self):
        app=self.pending_side_app();app.viewer_var.set('b')
        app._select_viewer()
        self.assertEqual(app.controller.position.viewer,'b')
        self.assertFalse(app.initial_verified)
        self.assertEqual(app.controller.phase,'paused')
        self.assertEqual(app.recorder.events[0]['type'],'viewer_identified')
        self.assertIn('同步当前棋盘',app.status_var.get())
        app.capture.assert_called_once_with()

    def test_continuous_monitor_does_not_request_hints_from_unknown_or_mismatched_board(self):
        for labels in (('?',)*90,ObservedPosition.initial().apply('g3g4',revealed='R').board):
            with self.subTest(labels=labels):
                app=self.async_app();app.initial_verified=True
                app.geometry=BoardGeometry(5,10,53,64)
                app.screen_var=Var();app._persist_recognition=Mock()
                app._request_hint=Mock();app._try_observed_transition=Mock()
                app._last_labels=None;app._stable_count=0
                observation=ScreenObservation('board',app.geometry,labels,(1.0,)*90)
                app._assistance_observed(observation)
                app._assistance_observed(observation)
                app._request_hint.assert_not_called()
                if observation.complete:
                    app._try_observed_transition.assert_called_once_with(labels,observation.confidence)
                else:
                    app._try_observed_transition.assert_not_called()

    def test_continuous_hints_wait_for_new_capture_instead_of_cached_matching_board(self):
        app=self.async_app();app.initial_verified=True;app.labels=app.controller.position.board
        app.confidence=(1.0,)*90;app._ack_deadline=None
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

    def test_resume_waits_for_pending_confirmation_or_sync(self):
        for name in ('confirm','assist_sync','snapshot_sync','analysis_transition'):
            with self.subTest(job=name):
                app=self.async_app();app._pause();received=[]
                app._launch(name,lambda:'authorized update',received.append)
                self.await_job(app);app._resume()
                self.assertIn('等待',app.status_var.get())
                self.assertFalse(app.monitoring)
                self.assertEqual(app.controller.phase,'paused')
                app._drain()
                self.assertEqual(received,['authorized update'])
                app._resume()
                self.assertEqual(app.controller.phase,'waiting_our_turn')

    def test_clear_matching_frames_restart_continuous_hints_after_unknown_frame(self):
        app=self.async_app();app.initial_verified=True
        app.geometry=BoardGeometry(5,10,53,64)
        app.screen_var=Var();app._persist_recognition=Mock();app._request_hint=Mock()
        app._assistance_observed(ScreenObservation('board',app.geometry))
        clear=ScreenObservation('board',app.geometry,app.controller.position.board,(1.0,)*90)
        app._assistance_observed(clear)
        app._request_hint.assert_not_called()
        app._assistance_observed(clear)
        app._request_hint.assert_called_once_with()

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

    def test_waiting_frames_keep_monitoring_without_assigning_a_side(self):
        for scene in ('unknown','ready','matching'):
            with self.subTest(scene=scene):
                app=self.pending_side_app()
                app._assistance_observed(ScreenObservation(scene=scene))
                self.assertIsNone(app.controller)
                self.assertEqual(app._session_viewer,'unknown')
                self.assertTrue(app.monitoring)
                self.assertFalse(app._cancel.is_set())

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

    def test_recognition_result_is_current_without_controller(self):
        app=self.async_app();app.controller=None;app.info=object();app.geometry=None
        app._session_viewer='unknown';app._session_mode='manual';app._session_candidate_id='default'
        app._screen_generation=0;app._action_generation=0
        received=[]
        app._launch('recognize',lambda:'fresh frame',received.append)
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

    def test_window_metadata_never_persists_hwnd_or_player_title(self):
        metadata=EvaluationApp.safe_window_metadata(SimpleNamespace(title='Player Name',hwnd=123,left=-1,top=0,width=600,height=800))
        self.assertNotIn('Player Name',str(metadata))
        self.assertNotIn('hwnd',metadata)

    def test_uncertain_auto_action_cannot_be_resumed_or_requested_again(self):
        app=EvaluationApp.__new__(EvaluationApp)
        controller=LiveController(ObservedPosition.initial(),'default','auto')
        controller.restore_attempts([{'type':'execution_started','payload':{'position_hash':controller.position.position_hash}}])
        app.controller=controller;app.monitoring=False;app.status_var=Var()
        app._sync=lambda:None
        app._resume()
        self.assertEqual(controller.phase,'paused')
        self.assertTrue(controller.requires_reconciliation)
        self.assertIn('核对平台棋盘',app.status_var.get())
        self.assertFalse(app.monitoring)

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
        app._ack_deadline=None;app.outcome_var.set('胜')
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
        app.status_var=Var()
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
        app._ack_deadline=None;app._legal_cache=None;app.status_var=Var();app._sync=lambda:None
        app._image_live=False
        app._launch=lambda _name,work,done,_kind:done(work())
        app._confirm_transition(before,'a3a4','P',None,'human')
        self.assertEqual(adapter.positions,[before.position_hash])

    def test_request_hint_does_not_repeat_same_position_after_suggestion_exists(self):
        app=self.async_app()
        from live_evaluation.contracts import MoveSuggestion
        app.adapter=SimpleNamespace(suggest=Mock(return_value=MoveSuggestion(
            'a3a4',app.controller.position.position_hash,'default',elapsed_ms=1.0,
            info={'legal_moves':['a3a4']})))
        app.initial_verified=True;app.info=None;app.status_var=Var();app._finish_pending=False
        app.recorder=SimpleNamespace(append=lambda *_args:None)
        app._launch=lambda _name,work,done,_kind:done(work())
        app._request_hint()
        app._request_hint()
        app.adapter.suggest.assert_called_once()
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
        app.status_var=Var();app._sync=lambda:None
        app._launch=lambda _name,work,done,_kind:done(work())
        app._confirm_transition(before,'a3a4','P',None,'human')
        self.assertEqual(app.controller.position.history,('a3a4P',))
        self.assertEqual((app.controller.position.viewer,app.controller.position.side_to_move),('b','b'))
        self.assertNotEqual(app.controller.position.position_hash,before.position_hash)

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
        app.phase_var=Var();app.hint_var=Var();app._assist_notice=''
        app.recognizer=object();app.geometry=BoardGeometry(5,10,53,64)
        app._observation=ScreenObservation('board',app.geometry,app.controller.position.board,(1.0,)*90)
        app._render=lambda:None
        app._jobs=set()
        app._sync=EvaluationApp._sync.__get__(app)
        app._sync()
        self.assertEqual(states[-1],'disabled')
        app.controller.position=ObservedPosition.initial();app.controller.phase='waiting_our_turn'
        app._sync();self.assertEqual(states[-1],'normal')
        app.controller.suggestion=SimpleNamespace(move='a3a4',elapsed_ms=1)
        app.controller.phase='suggestion_ready';app._sync()
        self.assertEqual(states[-1],'disabled')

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
