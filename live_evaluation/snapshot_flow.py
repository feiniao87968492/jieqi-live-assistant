"""Desktop coordination for public snapshots and explicitly labelled turn hypotheses."""
import hashlib
import threading
import time

from . import windows
from .controller import LiveController
from .engine_adapter import EngineAdapterError, EngineCancelled, EngineTerminalPosition
from .observed_state import ObservedPosition, ObservationError
from .perception import infer_transition
from .snapshot import PendingAnalysis


class SnapshotWorkflow:
    def _record_analysis_gate(self,stage,state,observation,reason,**details):
        if not getattr(self,'recorder',None):return
        board_hash=hashlib.sha256(''.join(observation.board).encode()).hexdigest()
        signature=(stage,state,board_hash,reason)
        if signature==getattr(self,'_last_analysis_gate',None):return
        self.recorder.append('analysis_gate',{'stage':stage,'state':state,'reason':reason,
            'board_hash':board_hash,'stable_frames':getattr(self,'_stable_count',0),**details})
        self._last_analysis_gate=signature

    def _invalidate_analysis(self):
        self._cancel_precompute('analysis_invalidated')
        self._action_generation = getattr(self, '_action_generation', 0) + 1
        self._cancel.set()
        self._cancel = threading.Event()
        self._analysis_results = {}
        self._analysis_legal = {}

    def _begin_snapshot(self, observation):
        if not self.monitoring or not observation.complete:
            return
        if self._jobs.intersection({'snapshot_sync', 'execute', 'confirm', 'correct', 'finish'}):
            return
        try:
            previous = self.controller.position if self.controller else getattr(getattr(self, '_snapshot', None), 'position', None)
            revision = previous.revision + 1 if previous else 1
            pending = PendingAnalysis.start(observation.board, revision)
        except ObservationError as error:
            self._record_analysis_gate('snapshot_validation','waiting',observation,str(error))
            self._assist_notice = '当前棋盘需复核：' + str(error)
            self.status_var.set(self._assist_notice)
            return
        self._invalidate_analysis()
        expected, geometry = self.info, observation.geometry
        controller = self.controller
        adapter = self.adapter
        gate={}
        verified=self._verified_analysis_frame(observation)
        self._record_analysis_gate('fresh_capture','checking',observation,'stable_board_candidate')
        def bounds(info):
            return info.left, info.top, info.width, info.height
        def work():
            state = pending
            # Unknown player need not block initial/first-move synchronization.
            if controller is None and getattr(self, '_snapshot', None) is None:
                initial = ObservedPosition.initial()
                if observation.board == initial.board:
                    state = PendingAnalysis(initial, 'w')
                else:
                    legal = adapter.legal_moves(initial)
                    found = infer_transition(initial, observation.board, legal, observation.confidence)
                    if found:
                        state = PendingAnalysis(initial.apply(*found), 'b')
            if bounds(windows.get_window(expected.hwnd)) != bounds(expected):
                gate['reason']='window_changed_before_capture';return None
            frame = verified if verified is not None else windows.capture_window(expected.hwnd)
            check = observation if verified is not None else self.recognizer.observe(frame, geometry=geometry, allow_vlm=False)
            if not check.complete:
                gate.update(reason='fresh_board_incomplete',scene=check.scene,unread_squares=list(check.unread_squares));return None
            if check.board != observation.board:
                gate.update(reason='fresh_board_changed',changed_squares=[chr(97+i%9)+str(i//9)
                    for i,(a,b) in enumerate(zip(check.board,observation.board)) if a!=b]);return None
            if check.geometry.red_bottom != geometry.red_bottom:
                gate['reason']='fresh_orientation_changed';return None
            if bounds(windows.get_window(expected.hwnd)) != bounds(expected):
                gate['reason']='window_changed_after_capture';return None
            return state, frame
        def done(value):
            if verified is not None and self._verified_analysis_frame(observation) is None:
                gate['reason']='matching_pair_expired';value=None
            if value is None:
                self._record_analysis_gate('fresh_capture','waiting',observation,**gate)
                self._last_labels = None; self._stable_count = 0
                self._assist_notice = '画面已变化，等待重新读取'
            else:
                state, frame = value
                evidence = self._save_evidence('analysis-root', frame, geometry=geometry)
                before = controller.position.to_dict() if controller else None
                self.recorder.append('analysis_started', {'analysis': state.to_dict(),
                    'before': before, 'source': 'stable_local_vision', 'evidence': evidence,
                    'history_incomplete': state.position.base_fen is not None,
                    'inventory_source': 'standard_minus_visible' if state.position.base_fen else 'opening',
                    'turn_source': 'unknown' if state.turn is None else 'opening'})
                if state.position.base_fen is None and len(state.position.history) == 1:
                    token = state.position.history[0]
                    self.recorder.append('analysis_move_observed', {'analysis': state.to_dict(),
                        'move': token[:4], 'token': token, 'side': 'w',
                        'own_move': getattr(self, '_session_viewer', 'unknown') == 'w',
                        'execution_mode': 'manual', 'confirmed': True,
                        'position_hash': ObservedPosition.initial().position_hash,
                        'source': 'unique_legal_opening', 'evidence': evidence})
                self.recorder.append('session_running', {'reason': 'Current board synchronized for analysis'})
                self._record_analysis_gate('fresh_capture','accepted',observation,'board_synchronized',
                    verification='matching_pair' if verified is not None else 'fresh_capture')
                if controller:
                    controller._stop.set(); controller.suggestion = None
                    controller.mode = 'manual'; controller.phase = 'paused'
                self._snapshot = state; self.controller = None
                self._mark_position_ready(observation)
                self._snapshot_auto_blocked = True
                self.initial_verified = True
                self._legal_cache = None; self._ack_deadline = None
                self._last_labels = None; self._stable_count = 0
                self._promote_analysis()
                self._assist_notice = '已从当前棋盘接入，正在准备建议'
                self._request_analysis()
                if self.controller and self.controller.phase=='waiting_our_turn':self._request_hint()
            self.status_var.set(self._assist_notice); self._sync()
        self._launch('snapshot_sync', work, done, 'recognition')

    def _promote_analysis(self):
        state = getattr(self, '_snapshot', None)
        viewer = getattr(self, '_session_viewer', 'unknown')
        if state is None or state.turn is None or viewer not in {'w', 'b'}:
            return
        position = state.resolve(viewer, state.turn)
        controller = LiveController(position, self._session_candidate_id, 'manual', self.recorder)
        self.recorder.append('analysis_resolved', {'position': position.to_dict(), 'mode': 'manual'})
        self.controller = controller
        self._snapshot = None
        self.initial_verified = True
        self._snapshot_auto_blocked = True
        self._analysis_results = {}; self._analysis_legal = {}
        if not self.monitoring:
            self.controller.pause('Analysis confirmed while paused')
        self._set_session_controls(True)

    def _choose_analysis_turn(self, side):
        state = getattr(self, '_snapshot', None)
        if state is None or side not in {'w', 'b'} or not self._session_is_active(): return
        if self._jobs.intersection({'snapshot_sync', 'analysis_transition', 'confirm', 'correct', 'finish'}):
            self.status_var.set('请等待当前局面核对完成'); return
        self._invalidate_analysis()
        selected = state.resolve(side, side)
        if state.position.history and selected.base_fen != state.position.base_fen:
            self.recorder.append('analysis_started', {'analysis': PendingAnalysis(selected, side).to_dict(),
                'before': state.position.to_dict(), 'history_incomplete': True,
                'source': 'manual_turn_override', 'turn_source': 'manual',
                'inventory_source': 'standard_minus_visible'})
        selected_state = PendingAnalysis(selected, side)
        self.recorder.append('analysis_turn_selected', {'analysis': selected_state.to_dict(), 'source': 'manual'})
        self._snapshot = selected_state
        self._promote_analysis()
        self.status_var.set('当前轮次已确认；我方阵营仍未知时继续显示双边建议')
        self._sync()

    def _request_analysis(self):
        state = getattr(self, '_snapshot', None)
        if state is None or not self.monitoring or not self.loop_var.get(): return
        if self._jobs.intersection({'analysis', 'snapshot_sync', 'analysis_transition', 'finish'}): return
        results = getattr(self, '_analysis_results', {})
        viewer=getattr(self,'_session_viewer','unknown')
        if viewer in {'w','b'}:order=(viewer,)
        else:order=('b','w') if state.turn=='b' else ('w','b')
        side = next((s for s in order if s not in results), None)
        if side is None: return
        position = state.for_side(side)
        self._assist_notice='正在计算'+('红方' if side=='w' else '黑方')+'建议'
        self.status_var.set(self._assist_notice)
        adapter, cancel = self.adapter, self._cancel
        started=time.monotonic()
        def work():
            try:
                suggestion = adapter.suggest(position, cancel_event=cancel)
                return {'suggestion': suggestion, 'legal': suggestion.info['legal_moves']}
            except EngineCancelled: raise
            except EngineTerminalPosition as error:
                return {'status': {'draw': '规则判和', 'stm_loss': '无可继续的合法着法或已判负',
                                   'stm_win': '规则判胜'}[error.judge], 'legal': []}
            except EngineAdapterError as error:
                return {'status': '分析暂不可用：' + str(error), 'legal': None}
        def done(result):
            if self._snapshot is not state or cancel.is_set(): return
            self._analysis_results[side] = result
            if result['legal'] is not None: self._analysis_legal[side] = result['legal']
            suggestion = result.get('suggestion')
            self.recorder.append('analysis_recommendation', {'side_assumption': side,
                'position_hash': position.position_hash,
                'suggestion': suggestion.to_dict() if suggestion else None,
                'status': result.get('status'), 'hypothetical': True,
                'timing':self._hint_timing(position,started)})
            self._sync()
            self._request_analysis()
        self._analysis_side=side
        self._launch('analysis', work, done, 'model')

    def _track_analysis(self, observation):
        state = self._snapshot
        if state.position.board == observation.board:
            self._request_analysis(); return
        if self._jobs.intersection({'analysis_transition', 'snapshot_sync', 'finish'}): return
        adapter, expected, geometry = self.adapter, self.info, observation.geometry
        verified=self._verified_analysis_frame(observation)
        cached = dict(getattr(self, '_analysis_legal', {}))
        def work():
            for side in ((state.turn,) if state.turn else ('w', 'b')):
                if side not in cached:
                    try: cached[side] = adapter.legal_moves(state.for_side(side))
                    except EngineTerminalPosition: cached[side] = []
            found = state.find_transition(observation.board, cached, observation.confidence)
            if found is None: return None
            frame = verified if verified is not None else windows.capture_window(expected.hwnd)
            check = observation if verified is not None else self.recognizer.observe(frame, geometry=geometry, allow_vlm=False)
            current = windows.get_window(expected.hwnd)
            if ((current.left,current.top,current.width,current.height) !=
                    (expected.left,expected.top,expected.width,expected.height)): return False
            if not check.complete or check.board != observation.board: return False
            return found, frame
        def done(value):
            if verified is not None and self._verified_analysis_frame(observation) is None:value=False
            if value is None:
                self._begin_snapshot(observation); return
            if value is False:
                self._last_labels = None; self._stable_count = 0; return
            found, frame = value
            self._invalidate_analysis()
            next_state = state.advance(*found)
            evidence = self._save_evidence('analysis-move', frame, geometry=geometry)
            self.recorder.append('analysis_move_observed', {'analysis': next_state.to_dict(),
                'move': found[1], 'source': 'unique_legal_transition',
                'token': next_state.position.history[-1], 'side': found[0],
                'own_move': found[0] == getattr(self, '_session_viewer', 'unknown'),
                'execution_mode': 'manual', 'confirmed': True,
                'position_hash': state.for_side(found[0]).position_hash,
                'evidence': evidence})
            self._snapshot = next_state
            self._mark_position_ready(observation)
            self._promote_analysis()
            self._assist_notice = '已按实际着法确认当前轮次'
            self.status_var.set(self._assist_notice); self._sync()
            if self.controller and self.controller.phase=='waiting_our_turn':self._request_hint()
            elif self._snapshot is not None:self._request_analysis()
        self._launch('analysis_transition', work, done, 'rules')

    def _enable_snapshot_auto(self):
        controller = self.controller
        if not controller or getattr(self, '_snapshot', None) is not None or not self.initial_verified:
            self.status_var.set('请先确认我方阵营和当前轮次'); return
        if not getattr(self, '_snapshot_auto_blocked', False): return
        if controller.phase in {'paused', 'finished', 'awaiting_confirmation'} or controller.requires_reconciliation:
            self.status_var.set('请先恢复辅助并核对实际走法'); return
        observation = getattr(self, '_observation', None)
        if not observation or not observation.complete or observation.board != controller.position.board:
            self.status_var.set('请等待当前棋盘识别清晰后再启用'); return
        self.recorder.append('execution_mode_changed', {'mode': 'auto', 'position': controller.position.to_dict()})
        controller.mode = 'auto'; self._snapshot_auto_blocked = False
        self.status_var.set('本分段自动点击已启用；执行前仍会重新核对棋盘')
        self._sync()

    def _analysis_hint_text(self):
        result = []
        viewer=getattr(self,'_session_viewer','unknown')
        for side, title in (('w', '红方'), ('b', '黑方')):
            if viewer in {'w','b'} and side!=viewer:continue
            entry = getattr(self, '_analysis_results', {}).get(side, {})
            suggestion = entry.get('suggestion')
            text = (f'{suggestion.move[:2]} → {suggestion.move[2:]}  {suggestion.elapsed_ms:.0f} ms'
                    if suggestion else entry.get('status', '正在分析…'))
            result.append(f'假设{title}走：{text}')
        return '\n\n'.join(result)
