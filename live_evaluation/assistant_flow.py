"""Automatic observation/synchronization workflow for the desktop panel."""
from __future__ import annotations

import threading
import time
import hashlib
from dataclasses import replace

from .recognition import ScreenObservation, LocalRecognizer
from .vision import ViewerDetection
from .synchronization import plan_sync
from . import windows


def window_bounds(info):
    return info.left, info.top, info.width, info.height


class AssistanceWorkflow:
    def _refresh_recognition(self):
        self._close_piece_menu()
        if self._closing:return
        if self.info is None:
            self.status_var.set('请先选择需要识别的窗口。');return
        if self._jobs.intersection({'execute','confirm','assist_sync','snapshot_sync','analysis_transition','finish','start'}):
            self.status_var.set('请等待落子或棋盘同步完成后再刷新识别。');return
        if getattr(self,'_recognition_refresh_pending',False):return
        self._cancel_precompute('recognition_refresh')
        self._recognition_refresh_pending=True
        self._screen_generation+=1;self._action_generation+=1
        self._cancel.set();self._cancel=threading.Event()
        self._observation=None;self.labels=self.confidence=None
        self._frame_candidate=None;self._verified_pair=None;self._visual_reader=None;self._pending_visual=None
        self._visual_retry=None
        self._pending_position_at=None
        self._last_labels=None;self._stable_count=0;self._observation_signature=None
        self._assist_notice='正在刷新识别：重新截屏并复核棋盘'
        self.status_var.set(self._assist_notice);self._sync()
        self._complete_recognition_refresh()

    def _complete_recognition_refresh(self):
        if self._closing:return
        # Let in-flight readers finish before clearing their caches; their old
        # results were invalidated above. Repeated clicks share this one queue.
        if self._jobs.intersection({'capture','recognize','hint','legal','execute','confirm',
                                   'assist_sync','snapshot_sync','analysis','analysis_transition','finish','start'}):
            self.root.after(100,self._complete_recognition_refresh);return
        self.recognizer.reset_cache();self._recognition_refresh_pending=False
        self._refresh_observation_pending=True
        self.capture()

    def _choose_assistance_side(self,side):
        self.viewer_var.set(side);self._select_viewer()

    def _check_local_services(self):
        from .local_services import ensure_services
        def done(report):
            states={'ready':'已就绪','loading':'加载中','unconfigured':'未配置','stopped':'未启动','error':'启动失败'}
            self.service_var.set('本地服务：'+ ' · '.join(f'{title} {states.get(report[key]["state"],"未知")}' for key,title in [('ocr','PaddleOCR'),('vlm','Qwen3-VL')]))
            details=[entry.get('reason','') for entry in report.values() if entry['state'] in {'error','unconfigured'}]
            if details:self.footer.set('；'.join(dict.fromkeys(details)))
            if any(entry['state']=='loading' for entry in report.values()):
                self.root.after(3000,self._check_local_services)
        self._launch('services',lambda:ensure_services(self.project_root),done,'services')

    def _capture_assistance(self):
        if self.info is None or self._closing:return
        if getattr(self,'_recognition_refresh_pending',False):return
        if self._jobs.intersection({'capture','recognize','assist_sync','snapshot_sync','analysis_transition','execute','confirm','finish'}):return
        expected=self.info
        self._capture_sequence=getattr(self,'_capture_sequence',0)+1
        capture_id=self._capture_sequence
        def work():
            started=time.monotonic()
            try:
                current=windows.get_window(expected.hwnd)
                frame=windows.capture_window(expected.hwnd)
                captured_at=time.monotonic()
                after=windows.get_window(expected.hwnd)
                if window_bounds(current)!=window_bounds(after):
                    return current,None,'窗口正在移动，等待稳定'
                return current,frame,'',{'id':capture_id,'at':captured_at,
                    'bounds':list(window_bounds(current)),'capture_ms':round((captured_at-started)*1000,1)}
            except (RuntimeError,OSError) as error:
                return expected,None,'等待目标窗口可见：'+str(error)
        self._launch('capture',work,self._assistance_frame,'recognition')

    def _assistance_frame(self,value):
        # A newer screenshot cannot inherit the preceding frame's certificate.
        self._verified_pair=None
        current,frame,reason=value[:3]
        capture=value[3] if len(value)>3 else {}
        if frame is None:
            self._close_piece_menu()
            self._image_live=False;self._image_time=None;self._pending_visual=None
            self._vision_epoch=getattr(self,'_vision_epoch',0)+1
            self._refresh_observation_pending=False
            self._observation=ScreenObservation(scene='occluded',reason=reason)
            self.labels=self.confidence=None;self._last_labels=None;self._stable_count=0
            self._verified_pair=None;self._frame_candidate=None
            self._assist_notice=reason;self.status_var.set(reason);self._sync();return
        resized=(current.width,current.height)!=(self.info.width,self.info.height)
        if window_bounds(current)!=window_bounds(self.info):
            # No action may retain coordinates from before a move/resize.
            self._cancel_precompute('window_changed',clear=False)
            self._screen_generation+=1;self._action_generation+=1;self._cancel.set()
            self._cancel=threading.Event();self.info=current
            if resized:
                self._close_piece_menu()
                self.geometry=self._observation=None
            self._last_labels=None;self._stable_count=0
            self._verified_pair=None;self._frame_candidate=None
            self._pending_position_at=None
        expected=self.info;geometry=self.geometry
        previous=getattr(self,'_observation',None)
        defer_preview=bool(self._unread_squares())
        def display_frame():
            self.image=frame;self._image_live=True;self._image_time=capture.get('at',time.monotonic())
            self._image_capture_id=capture.get('id')
        self.screen_var.set('已截取当前窗口，正在定位棋盘并读取可见棋子…')
        if not defer_preview:
            display_frame()
            self._render()
        def work():
            started=time.monotonic()
            # Fast marker detection still runs. Optional player-only VLM must
            # not delay complete-board tracking; unknown sides use dual hints.
            try:observation=self.recognizer.observe(frame,geometry=geometry,need_viewer=False,
                    allow_vlm=False,previous=previous,fixed_geometry=True)
            except Exception as error:
                observation=ScreenObservation(reason='识别暂未完成：'+str(error))
            observation=replace(observation,evidence={**observation.evidence,'capture':capture,
                'total_elapsed_ms':round((time.monotonic()-started)*1000,1)})
            try:valid=window_bounds(windows.get_window(expected.hwnd))==window_bounds(expected)
            except (RuntimeError,OSError):valid=False
            return observation,valid
        def done(value):
            observation,valid=value
            if defer_preview and self._observation is not previous:return
            if not valid:
                self._assist_notice='窗口已变化，正在重新定位';self.status_var.set(self._assist_notice)
                self._last_labels=None;self._stable_count=0;return
            if defer_preview:display_frame()
            self._assistance_observed(observation)
            pending=getattr(self,'_pending_visual',None)
            self._pending_visual=None
            if pending:self._apply_visual_read(*pending)
            self._start_visual_read(frame,self._observation)
        self._launch('recognize',work,done,'recognition')

    def _start_visual_read(self,frame,observation):
        if (observation.complete or not self.monitoring or 'vision' in self._jobs
                or not hasattr(self.recognizer,'fork')):return
        readings=observation.evidence.get('glyph_readings',{})
        if observation.geometry is not None and not any(observation.board[int(i)]=='?' for i in readings):return
        pixels=observation.evidence.get('square_pixels')
        key=hashlib.sha256((str((pixels,observation.unread_squares)).encode() if pixels else frame.tobytes())).hexdigest()
        retry=getattr(self,'_visual_retry',None)
        if retry and retry[0]==key and time.monotonic()<retry[1]:return
        self._visual_retry=(key,time.monotonic()+5)
        worker=getattr(self,'_visual_reader',None)
        if worker is None:
            worker=self._visual_reader=self.recognizer.fork()
        context=(self._generation,self._screen_generation,self.info,window_bounds(self.info),getattr(self,'_vision_epoch',0))
        source=frame.copy()
        self._launch('vision',lambda:worker._vlm(source,observation),
                     lambda visual:self._apply_visual_read(visual,context),'recognition')

    def _apply_visual_read(self,visual,context):
        generation,screen,info,bounds,epoch=context
        if (not self.monitoring or generation!=self._generation or screen!=self._screen_generation
                or self.info is not info or bounds!=window_bounds(self.info)
                or epoch!=getattr(self,'_vision_epoch',0)
                or not getattr(self,'_image_live',False)
                or getattr(self,'_recognition_refresh_pending',False)):return
        if self._jobs.intersection({'capture','recognize','execute','confirm','assist_sync','snapshot_sync',
                                    'analysis_transition'}):
            self._pending_visual=(visual,context);return
        try:
            if window_bounds(windows.get_window(info.hwnd))!=bounds:return
        except (RuntimeError,OSError):return
        current=getattr(self,'_observation',None)
        if current is None or not hasattr(self.recognizer,'merge_visual'):return
        merged=self.recognizer.merge_visual(self.image,current,visual)
        if merged is current:return
        merged=replace(merged,evidence={**merged.evidence,'capture':current.evidence.get('capture',{})})
        self._assistance_observed(merged)

    def _frame_context(self,observation):
        return (self._generation,self._screen_generation,window_bounds(self.info),observation.geometry)

    def _verified_analysis_frame(self,observation):
        pair=getattr(self,'_verified_pair',None)
        if (not pair or pair['observation'] is not observation or self._observation is not observation
                or not self.monitoring or pair['context']!=self._frame_context(observation)
                or time.monotonic()-pair['at']>2.5):return None
        return pair['frame']

    def _mark_position_ready(self,observation):
        self._position_ready_at=time.monotonic()
        pair=getattr(self,'_verified_pair',None)
        first_at=pair['first_at'] if pair and pair['observation'] is observation else observation.evidence.get('capture',{}).get('at',self._position_ready_at)
        self._position_observed_at=getattr(self,'_pending_position_at',None) or first_at
        self._pending_position_at=None
        self._timing_board=observation.board

    def _hint_timing(self,position,started):
        now=time.monotonic()
        timing={'search_ms':round((now-started)*1000,1)}
        if getattr(self,'_timing_board',None)==position.board:
            timing.update(queue_ms=round(max(0,started-self._position_ready_at)*1000,1),
                recognition_to_ready_ms=round((self._position_ready_at-self._position_observed_at)*1000,1),
                capture_to_hint_ms=round((now-self._position_observed_at)*1000,1))
        return timing

    def _assistance_observed(self,observation):
        self._verified_pair=None
        manual = getattr(self, '_manual_observation', None) is observation
        refreshing = getattr(self, '_refresh_observation_pending', False)
        unread=observation.unread_squares;unknown=len(unread)
        menu_square=getattr(self,'_piece_menu_square',None)
        if (observation.complete or observation.scene!='board' or observation.geometry is None
                or (menu_square is not None and menu_square not in unread)):
            self._close_piece_menu()
        if getattr(self,'_timing_generation',None)!=self._generation:
            self._timing_generation=self._generation;self._pending_position_at=None;self._timing_board=None
        self._observation=observation
        self._observation_time=time.monotonic()
        if manual:
            self._frame_candidate=None
            self._last_labels=None;self._stable_count=0
            self.status_var.set(self._assist_notice)
        elif refreshing:
            self._refresh_observation_pending=False
            if observation.complete:self._assist_notice='刷新完成：棋盘 90 格已读全'
            elif observation.scene=='board' and unread:
                self._assist_notice=f'刷新完成：还有 {unknown} 格未识别，请点击左侧棋盘高亮 "?" 格子手动选择棋子'
            else:self._assist_notice='刷新完成：'+(observation.reason or '当前未识别到棋盘')
            self.status_var.set(self._assist_notice)
        elif not observation.complete:
            if observation.scene in {'ready','matching'}:
                self._assist_notice='等待平台进入棋局；进入后自动同步'
            elif observation.scene=='board' and unread and (unknown<90 or observation.geometry is not None):
                squares='、'.join(unread[:8])+('…' if unknown>8 else '')
                self._assist_notice=f'有 {unknown} 格未识别（{squares}），请点击左侧棋盘高亮 "?" 格子手动选择棋子'
            else:self._assist_notice=observation.reason or '等待棋盘清晰显示；移开遮挡后会自动继续'
            self.status_var.set(self._assist_notice)
        self.labels=observation.board if observation.scene=='board' else None
        self.confidence=observation.confidence if observation.scene=='board' else None
        if observation.geometry is not None:
            g=observation.geometry;old=self.geometry
            changed=old is None or old.red_bottom!=g.red_bottom or max(abs(getattr(old,k)-getattr(g,k)) for k in ('left','top','right','bottom'))>2
            if changed:
                self.geometry=g;self._screen_generation+=1
                self._cancel.set();self._cancel=threading.Event();self._action_generation+=1
        elapsed=observation.evidence.get('total_elapsed_ms',observation.evidence.get('elapsed_ms',0))
        self.screen_var.set(f'场景 {observation.scene}　未知格 {unknown}/90　{elapsed:.0f} ms　{observation.backend}')
        self._persist_recognition(observation)
        if not self._session_is_active() or not self.monitoring:
            if manual and observation.complete:
                self.root.after(120,self.capture)
            elif observation.complete and not refreshing:
                self._assist_notice=('棋盘 90 格已读全，点击“继续辅助”恢复监测。' if self._session_is_active() else
                                     '棋盘 90 格已读全，点击“开始辅助”接入当前棋局。')
                self.status_var.set(self._assist_notice)
            self._sync();return
        if self.controller and self.initial_verified and self.controller.phase in {'paused','finished'}:
            self._sync();return
        reference=(self.controller.position if self.controller else
                   getattr(getattr(self,'_snapshot',None),'position',None))
        capture=observation.evidence.get('capture',{})
        if reference and observation.complete and observation.board==reference.board:
            self._pending_position_at=None
        elif capture.get('at') is not None and getattr(self,'_pending_position_at',None) is None:
            self._pending_position_at=capture['at']
        if reference and (not observation.complete or observation.board!=reference.board):
            self._cancel_precompute('board_changed',clear=False)
            # Cancel searches/clicks as soon as a changed frame arrives, even
            # before it is stable enough to become a new observation.
            if self._jobs.intersection({'hint','analysis','execute'}) or (self.controller and self.controller.suggestion):
                self._action_generation+=1;self._cancel.set();self._cancel=threading.Event()
                if self.controller:
                    self.controller.suggestion=None
                    if self.controller.phase=='suggestion_ready':self.controller.phase=self.controller._turn_phase()
            self._analysis_results={}
        if not observation.complete:
            self._last_labels=None;self._stable_count=0
            candidate=getattr(self,'_frame_candidate',None)
            if candidate and (candidate['context']!=self._frame_context(observation) or any(
                    b!='?' and a!=b for a,b in zip(candidate['observation'].board,observation.board))):
                self._frame_candidate=None
            self._sync();return
        if self.controller is None:
            selected=self.viewer_var.get()
            automatic=observation.viewer in {'w','b'} and observation.viewer_confidence>=.90
            if selected in {'w','b'} and getattr(self,'_session_viewer','unknown')=='unknown':
                self._confirm_viewer(selected,source='manual',confidence=1.0,evidence={})
            elif automatic and getattr(self,'_session_viewer','unknown')=='unknown':
                details=dict(observation.evidence.get('viewer_detection',{}).get('details') or {})
                if observation.viewer_source=='local_vlm_marker':
                    payload=observation.evidence.get('vlm',{})
                    marker=LocalRecognizer.normalized_geometry(payload.get('viewer_box'),self.image,marker=True)
                    details.update({'box':[int(marker.left),int(marker.top),int(marker.right),int(marker.bottom)],
                                    'description':payload.get('viewer_evidence','')})
                self._apply_viewer_detection(ViewerDetection(observation.viewer,observation.viewer_confidence,
                    observation.viewer_source,details),self.image)
            elif not manual:
                self._assist_notice='棋盘已读全；阵营未知时先给出双边建议，也可选择我方红黑'
        viewer=self.controller.position.viewer if self.controller else getattr(self,'_session_viewer','unknown')
        if viewer in {'w','b'} and observation.viewer is not None and observation.viewer_confidence>=.90 and observation.viewer!=viewer:
            self._pause();self._assist_notice='阵营标记与已确认我方不同，请核对窗口和会话'
            self.status_var.set(self._assist_notice);return
        current=observation.board
        self._stable_count=self._stable_count+1 if current==self._last_labels else 1
        self._last_labels=current
        capture=observation.evidence.get('capture',{})
        if capture.get('id') and capture.get('bounds')==list(window_bounds(self.info)):
            context=self._frame_context(observation);candidate=getattr(self,'_frame_candidate',None)
            matches=bool(candidate and candidate['context']==context and candidate['observation'].board==current)
            distinct=matches and candidate['id']!=capture['id']
            self._stable_count=2 if distinct else 1
            if distinct and time.monotonic()-capture['at']<=2.5:
                self._verified_pair={'observation':observation,'context':context,'at':capture['at'],
                    'first_at':candidate['at'],'frame':self.image.copy()}
            self._frame_candidate={'observation':observation,'context':context,'id':capture['id'],'at':capture['at']}
        if self._stable_count<2:
            self._record_analysis_gate('stability','waiting',observation,'need_two_matching_frames')
            if not manual:self._assist_notice='正在核对连续画面，等待棋盘稳定'
            if manual or capture.get('id'):self.root.after(120,self.capture)
            self.status_var.set(self._assist_notice);self._sync();return
        if getattr(self,'_snapshot',None) is not None:
            self._track_analysis(observation)
        elif self.controller is None:
            self._begin_snapshot(observation)
        elif not self.initial_verified:
            self._synchronize_assistance(observation)
        elif current!=self.controller.position.board:
            self._assist_notice='正在核对屏幕上的实际着法'
            self._try_observed_transition(current,observation.confidence)
        else:
            self._assist_notice=''
            if self.controller.phase=='waiting_our_turn' and self.loop_var.get() and 'hint' not in self._jobs:
                self._request_hint()
            elif self.controller.phase=='suggestion_ready' and self.controller.mode=='auto' and self.loop_var.get():
                self._execute()
        self._sync()

    def _synchronize_assistance(self,observation):
        if 'assist_sync' in self._jobs:return
        controller=self.controller;position=controller.position;adapter=self.adapter
        expected=self.info;geometry=observation.geometry
        self._assist_notice='正在同步初局或红方已经走完的首着'
        self.status_var.set(self._assist_notice)
        verified=self._verified_analysis_frame(observation)
        def work():
            legal=adapter.legal_moves(position)
            decision=plan_sync(position,observation,legal,initial_verified=False)
            if decision.action not in {'initial','opening'}:return decision,legal,None
            current=windows.get_window(expected.hwnd)
            if window_bounds(current)!=window_bounds(expected):return None,legal,None
            frame=verified if verified is not None else windows.capture_window(expected.hwnd)
            check=observation if verified is not None else self.recognizer.observe(frame,geometry=geometry,allow_vlm=False)
            if not check.complete or check.board!=observation.board:return None,legal,None
            after=windows.get_window(expected.hwnd)
            if window_bounds(after)!=window_bounds(expected):return None,legal,None
            return decision,legal,frame
        def done(value):
            decision,legal,frame=value
            if verified is not None and self._verified_analysis_frame(observation) is None:decision=None
            if decision is None:
                self._assist_notice='画面已变化，正在重新读取';self._last_labels=None;self._stable_count=0
            elif decision.action=='snapshot':
                self._begin_snapshot(observation);return
            elif decision.action in {'wait','repair'}:self._assist_notice=decision.reason
            elif decision.action=='conflict':self._pause();self._assist_notice=decision.reason
            else:
                evidence=self._save_evidence('initial',frame,geometry=geometry)
                self.recorder.append('initial_confirmed',{'source':'stable_local_vision',
                    'position':position.to_dict(),'board_observation':list(observation.board),
                    'unknown_squares':0,'evidence':evidence})
                if decision.action=='opening':
                    controller.confirm_move(decision.move,legal_moves=legal,revealed=decision.revealed,
                        evidence={'source':'stable_local_vision','frame':evidence})
                self.initial_verified=True;controller.resume()
                self._mark_position_ready(observation)
                self._legal_cache=None;self._last_labels=None;self._stable_count=0
                self._assist_notice='开局已同步，连续监测已开启'
            self.status_var.set(self._assist_notice);self._sync()
            if (decision and decision.action in {'initial','opening'} and self.controller
                    and self.controller.phase=='waiting_our_turn' and self.loop_var.get()):self._request_hint()
        self._launch('assist_sync',work,done,'rules')

    def _persist_recognition(self,observation):
        if not self.recorder or not self._session_is_active() or 'observation' in self._jobs:return
        signature=(observation.scene,observation.board,observation.viewer,observation.reason)
        if signature==self._observation_signature:return
        self._observation_signature=signature
        recorder=self.recorder;frame=self.image.copy();board_frame=frame.copy();geometry=observation.geometry
        startup=self.controller is None or not self.initial_verified
        failures=getattr(self,'_recognition_failure_frames',0)
        save_context=startup and observation.viewer is None and failures<3
        if save_context:self._recognition_failure_frames=failures+1
        def work():
            # Keep a bounded startup context so missing player markers can be
            # diagnosed. Ordinary move evidence continues to be board crops.
            context=None
            if save_context:
                frame.thumbnail((1100,1100));context=recorder.save_frame(frame,label='startup-context')
            evidence=self._save_evidence('observation',board_frame,geometry=geometry) if not save_context else None
            recorder.append('recognition',{'source':'visible_desktop','diagnostics':observation.diagnostics(),
                'board_labels':''.join(observation.board),'confidence':list(observation.confidence),
                'frame':evidence,'startup_context':context,'context_capture_limit':3})
        self._launch('observation',work,lambda _v:None,'storage')

    def _sync_assistance(self):
        if not hasattr(self,'recognizer'):return False
        active=self._session_is_active();controller=self.controller
        obs=getattr(self,'_observation',None)
        unread=bool(obs and obs.scene=='board' and not obs.complete and obs.unread_squares)
        manual=obs is not None and obs is getattr(self,'_manual_observation',None)
        if not active:
            self.phase_var.set('已结束' if self.recorder else '未开始')
            self.hint_var.set(self._assist_notice if unread or manual else '选择窗口 → 开始辅助')
            self.hint_button.configure(state='disabled')
        elif not self.monitoring:
            self.phase_var.set('已暂停')
            self.hint_var.set(self._assist_notice if unread or manual else '点击“继续辅助”后重新读取当前画面')
            self.hint_button.configure(state='disabled')
        elif getattr(self,'_snapshot',None) is not None:
            state=self._snapshot;color={'w':'红方','b':'黑方'}
            viewer=color.get(getattr(self,'_session_viewer','unknown'),'待选择')
            turn=color.get(state.turn,'未知')
            self.phase_var.set(f'当前局面分析　我方{viewer}　轮到{turn}')
            clear=bool(obs and not manual and obs.complete and obs.board==state.position.board)
            self.hint_var.set(self._analysis_hint_text() if clear else
                              self._assist_notice or '等待当前棋盘清晰、稳定后更新建议')
            self.hint_button.configure(state='normal' if clear else 'disabled')
        elif not controller or not self.initial_verified:
            self.phase_var.set('自动识别 / 等待确认')
            self.hint_var.set(self._assist_notice or '正在读取棋盘和我方阵营')
            self.hint_button.configure(state='disabled')
        else:
            p=controller.position;color={'w':'红方','b':'黑方'}
            phases={'waiting_our_turn':'轮到我方','waiting_opponent':'等待对手走棋','suggestion_ready':'建议已就绪',
                    'awaiting_confirmation':'等待实际落子确认','paused':'已暂停','finished':'已结束'}
            self.phase_var.set(f'{phases.get(controller.phase,controller.phase)}　我方{color[p.viewer]}　已记录{len(p.history)}着')
            clear=bool(obs and not manual and obs.complete and obs.board==p.board)
            if self._assist_notice:self.hint_var.set(self._assist_notice)
            elif controller.suggestion:
                s=controller.suggestion;self.hint_var.set(f'{s.move[:2]} → {s.move[2:]}\n{s.elapsed_ms:.0f} ms')
            else:self.hint_var.set('正在准备建议' if p.viewer==p.side_to_move else '等待对手实际走法；落子后自动记录')
            self.hint_button.configure(state='normal' if clear and controller.phase=='waiting_our_turn' and not controller.requires_reconciliation else 'disabled')
        for button in getattr(self,'side_buttons',[]):
            button.configure(state='normal' if active and getattr(self,'_session_viewer','unknown')=='unknown' else 'disabled')
        for button in getattr(self,'turn_buttons',[]):
            button.configure(state='normal' if active and getattr(self,'_snapshot',None) is not None else 'disabled')
        warning=getattr(self,'analysis_warning_var',None)
        if warning is not None:
            p=controller.position if controller else getattr(getattr(self,'_snapshot',None),'position',None)
            warning.set('历史不完整，暗子概率为近似估计；重复局面、长将长捉及步数判定从本分段起点计算。'
                        if p and p.base_fen else '')
        auto_button=getattr(self,'snapshot_auto_button',None)
        if auto_button is not None:
            auto_button.configure(state='normal' if active and controller and getattr(self,'_snapshot_auto_blocked',False) else 'disabled')
        self._render()
        return True
