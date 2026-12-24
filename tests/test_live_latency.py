"""Latency regressions use actual coordination and visible pixel evidence."""
from dataclasses import replace
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from live_evaluation.recognition import LocalRecognizer
from live_evaluation.observed_state import ObservedPosition
from live_evaluation.snapshot import PendingAnalysis
from live_evaluation.vision import BoardOrientationDetection
from tests import test_live_assistance as assistance_tests

observed=assistance_tests.observed


ASSETS=Path(__file__).resolve().parents[1]/'live_evaluation/assets'


class RecognitionLatencyTests(unittest.TestCase):
    def read_board(self):
        image=Image.open(ASSETS/'wooden-marker-board.png').convert('RGB')
        reader=LocalRecognizer()
        orientation=BoardOrientationDetection(True,.99,{'source':'visible_home_king_glyphs'})
        with patch.object(reader.orientation,'detect',return_value=orientation), \
             patch.object(reader,'glyphs',return_value=[{'text':'馬','confidence':.97},{'text':'卒','confidence':.99}]):
            first=reader.observe(image,allow_vlm=False,need_viewer=False)
        self.assertTrue(first.complete)
        return image,reader,first,orientation

    def test_second_frame_keeps_sampling_grid_and_reuses_unchanged_cover_despite_missing_circle(self):
        image,reader,first,orientation=self.read_board()
        g=first.geometry
        shifted=replace(g,left=g.left+1,right=g.right+1,top=g.top+.8,bottom=g.bottom+.8)
        circles=[(g.point(chr(97+i%9)+str(i//9))[0],g.point(chr(97+i%9)+str(i//9))[1],20)
                 for i,p in enumerate(first.board) if p!='.' and i!=5]
        with patch.object(reader.locator,'validate',return_value=(shifted,circles)), \
             patch.object(reader.orientation,'detect',return_value=orientation), \
             patch.object(reader,'glyphs',side_effect=AssertionError('unchanged pixels need no OCR')):
            second=reader.observe(image,geometry=g,previous=first,fixed_geometry=True,allow_vlm=False,need_viewer=False)
        self.assertEqual(second.geometry,g)
        self.assertEqual(second.board,first.board)
        self.assertEqual(len(second.evidence['reused_squares']),90)

    def test_changed_covered_face_is_not_reused(self):
        image,reader,first,orientation=self.read_board();g=first.geometry
        changed=image.copy();x,y=g.point('f0')
        ImageDraw.Draw(changed).rectangle((x-4,y-4,x+4,y+4),fill='white')
        with patch.object(reader.orientation,'detect',return_value=orientation):
            second=reader.observe(changed,geometry=g,previous=first,fixed_geometry=True,allow_vlm=False,need_viewer=False)
        self.assertNotIn('f0',second.evidence['reused_squares'])

    def test_visual_reading_merges_only_into_the_same_visible_pixels(self):
        image,reader,first,_=self.read_board();labels=list(first.board);labels[44]='?'
        fallback=replace(first,board=tuple(labels))
        visual=replace(first,evidence={**first.evidence,'glyph_resolutions':{
            '44':{'source':'vlm_only','glyph':'馬','kind':'N','confidence':.75}}})
        merged=reader.merge_visual(image,fallback,visual)
        self.assertEqual(merged.board,first.board)
        self.assertEqual(merged.evidence['visual_merged_squares'],['i4'])
        changed=image.copy();x,y=first.geometry.point('i4')
        ImageDraw.Draw(changed).rectangle((x-3,y-3,x+3,y+3),fill='white')
        self.assertEqual(reader.merge_visual(changed,fallback,visual).board,fallback.board)

    def test_checked_visual_glyph_supports_independent_fresh_verification_with_provenance(self):
        image,reader,first,orientation=self.read_board();labels=list(first.board);labels[44]='?'
        fallback=replace(first,board=tuple(labels));scores=list(first.confidence);scores[44]=.75
        visual=replace(first,confidence=tuple(scores),evidence={**first.evidence,'glyph_resolutions':{
            '44':{'source':'vlm_only','glyph':'馬','kind':'N','confidence':.75}}})
        merged=reader.merge_visual(image,fallback,visual)
        x,y=first.geometry.point('i4');r=round(min(first.geometry.file_spacing,first.geometry.rank_spacing)*.28)
        crop=image.crop((x-r,y-r,x+r,y+r)).convert('RGB').resize((160,160),Image.Resampling.BICUBIC)
        with patch.object(reader,'_request_glyphs',side_effect=AssertionError('fresh exact glyph should reuse checked visual result')):
            cached=reader.glyphs([crop])[0]
        self.assertEqual((cached['source'],cached['confidence']),('vlm_only',.75))
        with patch.object(reader.orientation,'detect',return_value=orientation):
            fresh=reader.observe(image,geometry=merged.geometry,previous=merged,fixed_geometry=True,allow_vlm=False,need_viewer=False)
        self.assertEqual(fresh.evidence['glyph_resolutions']['44']['source'],'vlm_only')


class WorkflowLatencyTests(unittest.TestCase):
    app=assistance_tests.WorkflowTests.app
    drain=assistance_tests.WorkflowTests.drain

    def test_visual_completion_waits_for_inflight_local_observation(self):
        app=self.app();labels=list(ObservedPosition.initial().board);labels[42]='?'
        fallback=replace(observed(ObservedPosition.initial()),board=tuple(labels),
            evidence={'glyph_readings':{'42':{'text':'倬','confidence':.9,'red':True}}})
        app._observation=fallback;app.recognizer.fork=Mock(return_value=Mock())
        app.recognizer.merge_visual=Mock(return_value=fallback);app._launch=Mock()
        app._start_visual_read(app.image,fallback)
        done=app._launch.call_args.args[2];app._jobs.add('recognize')
        done(fallback)
        app.recognizer.merge_visual.assert_not_called()

    def test_new_capture_invalidates_previous_pair_before_local_read_finishes(self):
        app=self.app();o=observed(ObservedPosition.initial())
        app._begin_snapshot=Mock()
        for capture_id in (1,2):
            current=replace(o,evidence={'capture':{'id':capture_id,'at':time.monotonic(),'bounds':[100,50,653,716]}})
            app._assistance_observed(current)
        self.assertIsNotNone(app._verified_analysis_frame(current))
        app._launch=Mock()
        app._assistance_frame((app.info,Image.new('RGB',app.image.size,'red'),'',
            {'id':3,'at':time.monotonic(),'bounds':[100,50,653,716]}))
        self.assertIsNone(app._verified_analysis_frame(current))

    def test_failed_capture_invalidates_late_visual_result(self):
        app=self.app();labels=list(ObservedPosition.initial().board);labels[42]='?'
        fallback=replace(observed(ObservedPosition.initial()),board=tuple(labels),
            evidence={'glyph_readings':{'42':{'text':'倬','confidence':.9,'red':True}}})
        app._observation=fallback;app.recognizer.fork=Mock(return_value=Mock())
        app.recognizer.merge_visual=Mock(return_value=observed(ObservedPosition.initial()));app._launch=Mock()
        app._start_visual_read(app.image,fallback);done=app._launch.call_args.args[2]
        app._assistance_frame((app.info,None,'capture failed'))
        done(fallback)
        app.recognizer.merge_visual.assert_not_called()
        self.assertEqual(app._observation.scene,'occluded')

    def test_visual_completion_cannot_survive_pause_and_resume(self):
        app=self.app();labels=list(ObservedPosition.initial().board);labels[42]='?'
        fallback=replace(observed(ObservedPosition.initial()),board=tuple(labels),
            evidence={'glyph_readings':{'42':{'text':'倬','confidence':.9,'red':True}}})
        app._observation=fallback;app.recognizer.fork=Mock(return_value=Mock())
        app.recognizer.merge_visual=Mock(return_value=fallback);app._launch=Mock()
        app._start_visual_read(app.image,fallback)
        done=app._launch.call_args.args[2]
        app._pause();app.monitoring=True
        done(fallback)
        app.recognizer.merge_visual.assert_not_called()

    def test_merging_one_capture_twice_cannot_replace_a_second_capture(self):
        app=self.app();o=observed(ObservedPosition.initial())
        o=replace(o,evidence={'capture':{'id':1,'at':time.monotonic(),'bounds':[100,50,653,716]}})
        app._begin_snapshot=Mock()
        app._assistance_observed(o);app._assistance_observed(o)
        app._begin_snapshot.assert_not_called()
        self.assertIsNone(app._verified_analysis_frame(o))

    def test_uncertain_frame_keeps_noncontradicted_candidate_for_next_validation(self):
        app=self.app();o=observed(ObservedPosition.initial());app._begin_snapshot=Mock()
        def stamped(observation,number):
            return replace(observation,evidence={'capture':{'id':number,'at':time.monotonic(),'bounds':[100,50,653,716]}})
        app._assistance_observed(stamped(o,1))
        labels=list(o.board);labels[5]='?'
        app._assistance_observed(stamped(replace(o,board=tuple(labels)),2))
        app._assistance_observed(stamped(o,3))
        app._begin_snapshot.assert_called_once()
        self.assertIsNotNone(app._verified_analysis_frame(app._observation))

    def test_pair_is_rejected_after_window_or_session_change(self):
        for change in ('window','session','age'):
            with self.subTest(change=change):
                app=self.app();o=observed(ObservedPosition.initial());app._begin_snapshot=Mock()
                for capture_id in (1,2):
                    current=replace(o,evidence={'capture':{'id':capture_id,'at':time.monotonic(),'bounds':[100,50,653,716]}})
                    app._assistance_observed(current)
                if change=='window':app.info.left+=30
                elif change=='session':app._generation+=1
                else:app._verified_pair['at']-=3
                self.assertIsNone(app._verified_analysis_frame(current))

    def test_normal_move_uses_second_frame_without_waiting_for_another_poll(self):
        from live_evaluation.controller import LiveController
        app=self.app();p=ObservedPosition.initial('b')
        app.controller=LiveController(p,'default','manual',app.recorder);app.initial_verified=True
        app.bank=Mock();app.move_var=assistance_tests.Var();app.reveal_var=assistance_tests.Var();app.captured_var=assistance_tests.Var()
        after=p.apply('a3a4','N');app.recognizer.observe.return_value=observed(after)
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window',side_effect=[app.image,app.image]) as capture:
            for _ in range(2):
                app._capture_assistance()
                while app._jobs:self.drain(app)
        self.assertEqual(capture.call_count,2)
        self.assertEqual(app.controller.position.history,('a3a4N',))

    def test_two_real_captures_start_analysis_without_a_third_capture(self):
        app=self.app();p=ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p')
        app.recognizer.observe.return_value=observed(p);app._request_analysis=Mock()
        with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window',side_effect=[app.image,app.image]) as capture:
            for _ in range(2):
                app._capture_assistance()
                while app._jobs:self.drain(app)
        self.assertEqual(capture.call_count,2)
        self.assertEqual(app._snapshot.position.board,p.board)
        gates=[call.args[1] for call in app.recorder.append.call_args_list if call.args[0]=='analysis_gate']
        self.assertTrue(any(g['state']=='accepted' and g.get('verification')=='matching_pair' for g in gates))

    def test_only_our_side_is_searched_when_viewer_is_known_and_turn_unknown(self):
        from live_evaluation.contracts import MoveSuggestion
        for viewer in ('w','b'):
            with self.subTest(viewer=viewer):
                app=self.app();app._snapshot=PendingAnalysis.start(ObservedPosition.initial().board)
                app._session_viewer=viewer;app._analysis_results={};app._analysis_legal={}
                sides=[]
                def suggest(position,**_):
                    sides.append(position.side_to_move)
                    move='a6a5' if position.viewer=='b' else 'a3a4'
                    return MoveSuggestion(move,position.position_hash,'default',info={'legal_moves':[move]})
                app.adapter.suggest=suggest
                app._request_analysis()
                while app._jobs:self.drain(app)
                self.assertEqual(sides,[viewer])
                self.assertEqual(set(app._analysis_results),{viewer})
                self.assertIsNone(app._snapshot.turn)
                self.assertIsNone(app.controller)
                recommendations=[c.args[1] for c in app.recorder.append.call_args_list if c.args[0]=='analysis_recommendation']
                self.assertEqual([r['side_assumption'] for r in recommendations],[viewer])
                self.assertTrue(all(r['timing']['search_ms']>=0 for r in recommendations))

    def test_slow_visual_request_does_not_block_next_capture(self):
        app=self.app();p=ObservedPosition.initial().apply('g3g4','R')
        labels=list(p.board);labels[42]='?'
        incomplete=replace(observed(p),board=tuple(labels),evidence={
            'glyph_readings':{'42':{'text':'倬','confidence':.9,'red':True}},'need_viewer':False})
        app.recognizer.observe.return_value=incomplete
        entered=threading.Event();release=threading.Event()
        def visual(*_args,**_kwargs):
            entered.set();release.wait(3);return incomplete
        worker=Mock();worker._vlm.side_effect=visual;app.recognizer.fork=Mock(return_value=worker)
        try:
            with patch('live_evaluation.assistant_flow.windows.get_window',return_value=app.info), \
                 patch('live_evaluation.assistant_flow.windows.capture_window',return_value=app.image):
                app._capture_assistance()
                while app._jobs.intersection({'capture','recognize'}):self.drain(app)
                self.assertTrue(entered.wait(.5),'visual fallback was not scheduled')
                app._capture_assistance()
                while app._jobs.intersection({'capture','recognize'}):self.drain(app)
                self.assertEqual(app.recognizer.observe.call_count,2)
                self.assertTrue(all(c.kwargs['allow_vlm'] is False for c in app.recognizer.observe.call_args_list))
                app.recognizer.fork.assert_called_once()
        finally:
            app.monitoring=False;release.set()
            while app._jobs:self.drain(app)
