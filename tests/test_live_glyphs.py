"""Regressions for clear glyphs obscured by wooden rims in OCR crops."""
import os
import time
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from live_evaluation.geometry import BoardGeometry
from live_evaluation.recognition import GLYPHS, LocalRecognizer, ScreenObservation, glyph_kind
from live_evaluation.observed_state import ObservedPosition


FIXTURE = Path(__file__).resolve().parents[1] / 'live_evaluation/assets/glyph-wood-rim.png'


def glyph_crops():
    with Image.open(FIXTURE) as image:
        return [image.crop((i * 160, 0, (i + 1) * 160, 160)).convert('RGB') for i in range(3)]


class GlyphRetryTests(unittest.TestCase):
    def test_riverbank_markers_use_grid_context_outside_their_centres(self):
        from live_evaluation.vision import BoardOrientationDetection
        with Image.open(FIXTURE.with_name('riverbank-marker-context.png')) as source:
            samples=source.convert('RGB')
        for n,label in enumerate(('white_ring_1','white_ring_2','green_dot','red_cover','black_cover')):
            for red_bottom in (False,True):
                with self.subTest(sample=label,red_bottom=red_bottom):
                    g=BoardGeometry(40,40,610,680,red_bottom)
                    image=Image.new('RGB',(660,720),(228,191,140))
                    sample=samples.crop((n*40,0,(n+1)*40,40))
                    if red_bottom:sample=sample.rotate(180)
                    x,y=g.point('g5');image.paste(sample,(x-20,y-20))
                    reader=LocalRecognizer()
                    orientation=BoardOrientationDetection(red_bottom,.99,{'source':'test_grid'})
                    with patch.object(reader.locator,'validate',return_value=(g,((x,y,32),))), \
                         patch.object(reader.orientation,'detect',return_value=orientation), \
                         patch.object(reader,'glyphs',side_effect=AssertionError('markers and blank covers need no OCR')):
                        observation=reader.observe(image,geometry=g,allow_vlm=False,need_viewer=False)
                    if n<3:
                        self.assertEqual(observation.board[51],'.')
                        self.assertTrue(observation.complete,observation.unread_squares)
                    else:
                        self.assertIn(observation.board[51],'Xx')

    def test_white_home_rank_markers_without_piece_circles_are_empty(self):
        from live_evaluation.vision import BoardOrientationDetection
        with Image.open(FIXTURE.with_name('white-marker-home-rank.png')) as source:
            markers=source.convert('RGB')
        for n,square in enumerate(('h9','b9','g9')):
            for red_bottom in (True,False):
                with self.subTest(square=square,red_bottom=red_bottom):
                    g=BoardGeometry(40,40,610,680,red_bottom)
                    image=Image.new('RGB',(660,720),(227,189,138))
                    marker=markers.crop((n*24,0,(n+1)*24,24))
                    if not red_bottom:marker=marker.rotate(180)
                    x,y=g.point(square);image.paste(marker,(x-12,y-12))
                    reader=LocalRecognizer()
                    orientation=BoardOrientationDetection(red_bottom,.99,{'source':'test_grid'})
                    with patch.object(reader.locator,'validate',return_value=(g,())), \
                         patch.object(reader.orientation,'detect',return_value=orientation), \
                         patch.object(reader,'glyphs',side_effect=AssertionError('empty markers need no OCR')):
                        observation=reader.observe(image,geometry=g,allow_vlm=False,need_viewer=False)
                    self.assertEqual(observation.board[int(square[1])*9+ord(square[0])-97],'.')
                    self.assertTrue(observation.complete,observation.unread_squares)

    def test_marker_only_uncertainty_does_not_request_irrelevant_vlm_analysis(self):
        labels=list(ObservedPosition.initial().board);labels[38]='?'
        fallback=ScreenObservation(scene='board',geometry=BoardGeometry(40,40,612,683),
            board=tuple(labels),confidence=tuple(0 if p=='?' else .95 for p in labels),
            evidence={'need_viewer':False,'glyph_readings':{},'transient_markers':['c4']})
        with patch('live_evaluation.recognition.request_json',side_effect=RuntimeError('unnecessary request')) as request:
            result=LocalRecognizer()._vlm(Image.new('RGB',(700,750),'tan'),fallback)
        request.assert_not_called()
        self.assertIs(result,fallback)
        self.assertFalse(result.complete)

    def test_wooden_empty_grid_and_white_move_markers_are_not_covered_pieces(self):
        import numpy as np
        background=np.asarray([205,169,132])
        for asset,edges in (('riverbank-empty-t.png',('top',)),
                            ('white-marker-river.png',('bottom',)),('white-marker-cross.png',())):
            with self.subTest(asset=asset):
                pixels=np.asarray(Image.open(FIXTURE.with_name(asset)).convert('RGB')).astype(float)
                self.assertTrue(LocalRecognizer._empty_grid_cross(pixels,background,edges=edges))
        covered=np.asarray(Image.open(FIXTURE.with_name('wood-covered-centre.png')).convert('RGB')).astype(float)
        self.assertFalse(LocalRecognizer._empty_grid_cross(covered,background,edges=('left',)))
        from PIL import ImageDraw
        covered_image=Image.fromarray(covered.astype('uint8'));draw=ImageDraw.Draw(covered_image)
        draw.ellipse((4,4,19,19),outline='white',width=2);draw.ellipse((9,9,14,14),fill='white')
        self.assertFalse(LocalRecognizer._empty_grid_cross(np.asarray(covered_image).astype(float),background))

    def test_wooden_riverbank_empty_square_does_not_block_snapshot_entry(self):
        from live_evaluation.vision import BoardOrientationDetection
        image=Image.open(FIXTURE.with_name('wooden-marker-board.png')).convert('RGB')
        recognizer=LocalRecognizer()
        with patch.object(recognizer.orientation,'detect',return_value=BoardOrientationDetection(True,.99,{'source':'visible_home_king_glyphs'})), \
             patch.object(recognizer,'glyphs',return_value=[{'text':'馬','confidence':.97},{'text':'卒','confidence':.99}]):
            observation=recognizer.observe(image,allow_vlm=False,need_viewer=False)
        expected=ObservedPosition.initial().apply('i3i4','N').apply('e6e5','p')
        self.assertEqual(observation.board,expected.board)
        self.assertTrue(observation.complete,observation.diagnostics())
        self.assertEqual(ObservedPosition.from_snapshot(observation.board,'w','w').board,expected.board)

    def test_lower_threshold_does_not_alias_non_chess_text_to_a_piece(self):
        image=Image.open(FIXTURE.with_name('flat-covered-opening.png')).convert('RGB')
        recognizer=LocalRecognizer()
        def glyphs(patches,**_kwargs):
            texts=('帅','将') if len(patches)==2 else ('倬',)*len(patches)
            return [{'text':text,'confidence':.99} for text in texts]
        with patch.object(recognizer,'glyphs',side_effect=glyphs):
            observation=recognizer.observe(image,allow_vlm=False,need_viewer=False)
        self.assertEqual(observation.board[36],'?')
        self.assertFalse(observation.complete)

    def test_variant_glyphs_at_moderate_confidence_do_not_block_the_board(self):
        image=Image.open(FIXTURE.with_name('flat-covered-opening.png')).convert('RGB')
        for glyph,kind in (('车','R'),('車','R'),('俥','R'),('伡','R'),('亻 車','R'),
                           ('彳車','R'),('車','R'),('马','N'),('馬','N'),('傌','N'),
                           ('亻 馬','N'),('彳马','N')):
            with self.subTest(glyph=glyph):
                recognizer=LocalRecognizer()
                def glyphs(patches,**_kwargs):
                    if len(patches)==2:
                        return [{'text':text,'confidence':.99} for text in ('帅','将')]
                    return [{'text':glyph,'confidence':.72} for _ in patches]
                with patch.object(recognizer,'glyphs',side_effect=glyphs), \
                     patch.object(recognizer,'_vlm',side_effect=lambda _image,fallback,*_args:fallback) as vlm:
                    observation=recognizer.observe(image,need_viewer=False)
                self.assertEqual(observation.board,ObservedPosition.initial().apply('a3a4',kind).board)
                self.assertTrue(observation.complete,observation.diagnostics())
                self.assertAlmostEqual(observation.confidence[36],.72)
                vlm.assert_not_called()

    def test_scaled_highlighted_grid_cross_is_empty(self):
        import numpy as np
        pixels=np.asarray(Image.open(FIXTURE.with_name('highlighted-empty-cross.png')).convert('RGB')).astype(float)
        self.assertTrue(LocalRecognizer._empty_grid_cross(pixels,np.asarray([245,220,168])))

    def test_highlighted_double_grid_cross_is_empty(self):
        import numpy as np
        pixels=np.asarray(Image.open(FIXTURE.with_name('highlighted-double-cross.png')).convert('RGB')).astype(float)
        self.assertTrue(LocalRecognizer._empty_grid_cross(pixels,np.asarray([245,220,168])))

    def test_highlighted_edge_intersection_requires_the_matching_board_edge(self):
        import numpy as np
        with Image.open(FIXTURE.with_name('highlighted-edge-centre.png')) as source:
            for angle,edge,wrong in ((0,'top','bottom'),(90,'left','right'),
                                     (180,'bottom','top'),(270,'right','left')):
                with self.subTest(edge=edge):
                    pixels=np.asarray(source.rotate(angle).convert('RGB')).astype(float)
                    background=np.asarray([245,220,168])
                    self.assertTrue(LocalRecognizer._empty_grid_cross(pixels,background,edges=(edge,)))
                    if edge in ('top','bottom'):
                        self.assertFalse(LocalRecognizer._empty_grid_cross(pixels,background))
                    self.assertFalse(LocalRecognizer._empty_grid_cross(pixels,background,edges=(wrong,)))

    def test_highlighted_home_rank_source_can_sync_the_visible_knight_reveal(self):
        source=Image.open(FIXTURE.with_name('highlighted-edge-opening.png')).convert('RGB')
        expected=ObservedPosition.initial().apply('h0g2','A')
        for scale in (1,.8,1.25):
            for rotated in (False,True):
                with self.subTest(scale=scale,rotated=rotated):
                    image=source.rotate(180) if rotated else source
                    image=image.resize((round(image.width*scale),round(image.height*scale)),Image.Resampling.BICUBIC)
                    recognizer=LocalRecognizer()
                    def glyphs(patches,**_kwargs):
                        kings=('将','帅') if rotated else ('帅','将')
                        texts={1:('仕',),2:kings,3:('帅','仕','将')}[len(patches)]
                        return [{'text':text,'confidence':.99} for text in texts]
                    with patch.object(recognizer,'glyphs',side_effect=glyphs):
                        observation=recognizer.observe(image,allow_vlm=False,need_viewer=False)
                        self.assertEqual(observation.board,expected.board)
                        self.assertTrue(observation.complete,observation.diagnostics())
                        self.assertEqual(observation.geometry.red_bottom,rotated)
                        snapshot=ObservedPosition.from_snapshot(observation.board,'b','b')
                        self.assertEqual(snapshot.board,expected.board)
                        check=recognizer.observe(image,geometry=observation.geometry,allow_vlm=False,need_viewer=False)
                    self.assertTrue(check.complete,check.diagnostics())
                    self.assertEqual(check.board,expected.board)

    def test_flat_covered_pieces_are_not_sent_for_glyph_recognition(self):
        source=Image.open(FIXTURE.with_name('flat-covered-opening.png')).convert('RGB')
        for scale in (1,.8,1.25):
            with self.subTest(scale=scale):
                image=source.resize((round(source.width*scale),round(source.height*scale)),Image.Resampling.BICUBIC)
                recognizer=LocalRecognizer()
                def glyphs(patches,**_kwargs):
                    texts=['帅','将'] if len(patches)==2 else ['傌']*len(patches)
                    return [{'text':text,'confidence':.99} for text in texts]
                with patch.object(recognizer,'glyphs',side_effect=glyphs) as read:
                    observation=recognizer.observe(image,allow_vlm=False,need_viewer=False)
                expected=ObservedPosition.initial().apply('a3a4','N')
                self.assertEqual(observation.board,expected.board)
                self.assertTrue(observation.complete)
                self.assertEqual(len(read.call_args.args[0]),1)

    def test_non_piece_ocr_text_is_retried_despite_high_confidence(self):
        recognizer = LocalRecognizer()
        responses = [
            {'entries': [{'text': '宾', 'confidence': .92}, {'text': '宾', 'confidence': .94}]},
            {'entries': [{'text': '兵', 'confidence': .98}]},
        ]
        with patch('live_evaluation.recognition.request_json', side_effect=responses) as request:
            entry = recognizer.glyphs(glyph_crops()[:1])[0]
        self.assertEqual(entry['text'], '兵')
        self.assertGreaterEqual(entry['confidence'], .90)
        self.assertEqual(request.call_count, 2)
        self.assertIn('宾', [alternative['text'] for alternative in entry['alternatives']])

    def test_uncertain_reading_is_not_frozen_in_the_glyph_cache(self):
        recognizer = LocalRecognizer()
        low = {'text': '士', 'confidence': .86}
        high = {'text': '士', 'confidence': .99}
        with patch('live_evaluation.recognition.request_json', side_effect=[{'entries': [low, low]}, {'entries': [low]}]):
            recognizer.glyphs(glyph_crops()[1:2])
        with patch('live_evaluation.recognition.request_json', return_value={'entries': [high, high]}) as request:
            entry = recognizer.glyphs(glyph_crops()[1:2])[0]
        self.assertGreaterEqual(entry['confidence'], .90)
        self.assertTrue(request.called)

    def test_retry_outage_preserves_the_original_ocr_evidence(self):
        recognizer = LocalRecognizer()
        low = {'text': '士', 'confidence': .83}
        with patch('live_evaluation.recognition.request_json', side_effect=[
                {'entries': [low, low]}, RuntimeError('OCR busy')]):
            entry = recognizer.glyphs(glyph_crops()[1:2])[0]
        self.assertEqual(entry['text'], '士')
        self.assertLess(entry['confidence'], .90)

    def test_retry_stops_when_the_observation_budget_is_exhausted(self):
        recognizer = LocalRecognizer()
        low = {'text': '士', 'confidence': .83}
        with patch('live_evaluation.recognition.time.monotonic', side_effect=[100, 104]), \
             patch('live_evaluation.recognition.request_json', return_value={'entries': [low, low]}) as request:
            entry = recognizer.glyphs(glyph_crops()[1:2], deadline=103)[0]
        self.assertEqual(entry['text'], '士')
        self.assertLess(entry['confidence'], .90)
        request.assert_called_once()

    @unittest.skipUnless(os.environ.get('LIVE_VISION_SMOKE') == '1', 'requires the local PaddleOCR service')
    def test_real_ocr_reads_wooden_pawn_advisor_and_rook_without_vlm(self):
        recognizer = LocalRecognizer()
        entries = recognizer.glyphs(glyph_crops())
        for expected, entry in zip(('P', 'A', 'R'), entries):
            with self.subTest(expected=expected, entry=entry):
                self.assertEqual([GLYPHS[c] for c in entry['text'] if c in GLYPHS], [expected])
                self.assertGreaterEqual(entry['confidence'], .90)

    @unittest.skipUnless(os.environ.get('LIVE_VISION_SMOKE') == '1', 'requires local OCR and VLM services')
    def test_real_reported_boards_reach_complete_fresh_observations(self):
        cases=(('wooden-marker-board.png',ObservedPosition.initial().apply('i3i4','N').apply('e6e5','p')),
               ('large-piece-snapshot.png',ObservedPosition.initial().apply('g0e2','N').apply('c6c5','p').apply('i3i4','R')))
        for asset,expected in cases:
            with self.subTest(asset=asset):
                image=Image.open(FIXTURE.with_name(asset)).convert('RGB');recognizer=LocalRecognizer();geometry=None
                busy_deadline=time.monotonic()+20
                for _ in range(3):
                    while True:
                        observation=recognizer.observe(image,geometry=geometry,need_viewer=False)
                        if observation.evidence.get('vlm_error')!='本地服务返回 HTTP 429' or time.monotonic()>=busy_deadline:break
                        # Another assistant process can own the single-request
                        # GPU service. Retry contention, never wrong readings.
                        time.sleep(1);recognizer.reset_cache()
                    geometry=observation.geometry
                    if observation.complete:break
                self.assertTrue(observation.complete,observation.diagnostics())
                self.assertEqual(observation.board,expected.board)
                fresh=recognizer.observe(image,geometry=geometry,allow_vlm=False,need_viewer=False)
                self.assertTrue(fresh.complete,fresh.diagnostics())
                self.assertEqual(fresh.board,expected.board)

    @unittest.skipUnless(os.environ.get('LIVE_VISION_SMOKE') == '1', 'requires local OCR and VLM services')
    def test_real_highlighted_home_rank_opening_and_fresh_check(self):
        image=Image.open(FIXTURE.with_name('highlighted-edge-opening.png')).convert('RGB')
        expected=ObservedPosition.initial().apply('h0g2','A')
        recognizer=LocalRecognizer()
        observation=recognizer.observe(image,need_viewer=False)
        self.assertTrue(observation.complete,observation.diagnostics())
        self.assertEqual(observation.board,expected.board)
        self.assertEqual(ObservedPosition.from_snapshot(observation.board,'b','b').board,expected.board)
        check=recognizer.observe(image,geometry=observation.geometry,allow_vlm=False,need_viewer=False)
        self.assertTrue(check.complete,check.diagnostics())
        self.assertEqual(check.board,expected.board)

    @unittest.skipUnless(os.environ.get('LIVE_VISION_SMOKE') == '1', 'requires local OCR and VLM services')
    def test_real_traditional_rook_and_horse_with_visual_fallback_and_fresh_check(self):
        with Image.open(FIXTURE.with_name('glyph-traditional-radical.png')) as source:
            crops=[source.crop((i*160,0,(i+1)*160,160)).convert('RGB') for i in range(2)]
        recognizer=LocalRecognizer();entries=recognizer.glyphs(crops)
        geometry=BoardGeometry(80,80,720,800)
        for expected,crop,entry in zip(('R','N'),crops,entries):
            with self.subTest(expected=expected):
                if glyph_kind(entry['text'])==expected and entry['confidence']>=.70:continue
                image=Image.new('RGB',(800,880),'white')
                # The actual crop fills the 0.35-spacing region sent to VLM.
                image.paste(crop.resize((56,56),Image.Resampling.BICUBIC),(52,52))
                labels=list(ObservedPosition.initial().board);labels[81]='?'
                fallback=ScreenObservation('board',geometry,tuple(labels),(.95,)*90,
                    evidence={'need_viewer':False,'glyph_readings':{'81':{**entry,'red':True}}})
                busy_deadline=time.monotonic()+20
                while True:
                    observation=recognizer._vlm(image,fallback)
                    if observation.evidence.get('vlm_error')!='本地服务返回 HTTP 429' or time.monotonic()>=busy_deadline:break
                    time.sleep(1);recognizer.reset_cache()
                self.assertEqual(observation.board[81],expected,observation.diagnostics())
                self.assertTrue(observation.complete,observation.diagnostics())
                radius=round(geometry.file_spacing*.28)
                fresh=image.crop((80-radius,80-radius,80+radius,80+radius)).resize((160,160),Image.Resampling.BICUBIC)
                with patch('live_evaluation.recognition.request_json') as request:
                    check=recognizer.glyphs([fresh])[0]
                request.assert_not_called()
                self.assertEqual(glyph_kind(check['text']),expected)
                self.assertGreaterEqual(check['confidence'],.70)

    @unittest.skipUnless(os.environ.get('LIVE_VISION_SMOKE') == '1', 'requires local OCR and VLM services')
    def test_real_flat_covered_opening_and_fresh_check_match_all_ninety_squares(self):
        image=Image.open(FIXTURE.with_name('flat-covered-opening.png')).convert('RGB')
        recognizer=LocalRecognizer()
        busy_deadline=time.monotonic()+20
        while True:
            observation=recognizer.observe(image,need_viewer=False)
            if observation.evidence.get('vlm_error')!='本地服务返回 HTTP 429' or time.monotonic()>=busy_deadline:break
            # The running assistant shares this single-request GPU service.
            # Retry contention only; never retry away incorrect glyph readings.
            time.sleep(1);recognizer.reset_cache()
        expected=ObservedPosition.initial().apply('a3a4','N')
        self.assertTrue(observation.complete,observation.diagnostics())
        self.assertEqual(observation.board,expected.board)
        check=recognizer.observe(image,geometry=observation.geometry,allow_vlm=False,need_viewer=False)
        self.assertTrue(check.complete,check.diagnostics())
        self.assertEqual(check.board,expected.board)


if __name__ == '__main__':
    unittest.main()
