"""Local desktop control panel; model work never runs on Tk's UI thread."""
from __future__ import annotations

import hashlib
from pathlib import Path
import queue
import threading
import time

from . import __version__
from .candidates import load_candidates
from .controller import LiveController
from .contracts import BOARD_CONFIDENCE_THRESHOLD
from .engine_adapter import EngineAdapter, EngineCancelled, EngineTerminalPosition
from .manual_override import (
    apply_manual_square_to_observation, build_piece_menu_items,
    find_clickable_unread_square, unread_square_color_hint,
)
from .observed_state import ObservedPosition
from .perception import infer_transition
from .recording import SessionRecorder
from .vision import ReadyDetector
from .recognition import LocalRecognizer
from .assistant_flow import AssistanceWorkflow, window_bounds
from .snapshot_flow import SnapshotWorkflow
from .ponder import ReplyPrecomputer
from .ponder_flow import PrecomputeWorkflow
from . import windows

class _ClickPort:
    def __init__(self, expected):
        self.expected = expected

    def guard(self, x, y):
        windows.assert_clickable(self.expected.hwnd, self.expected.left + x,
                                 self.expected.top + y, self.expected)

    def click(self, x, y):
        windows.click_point(self.expected.left + x, self.expected.top + y)


def source_identity(root: Path) -> str:
    """Hash producing Python sources without opening any research data."""
    digest = hashlib.sha256()
    for path in sorted((root / 'live_evaluation').glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def dispose_async_session(value):
    """A late session result owns both an engine and a recorder lock."""
    for resource in value[:2]:
        try:resource.close()
        except Exception:pass


class EvaluationApp(AssistanceWorkflow, SnapshotWorkflow, PrecomputeWorkflow):
    @staticmethod
    def safe_window_metadata(info):
        return {'left': int(info.left), 'top': int(info.top),
                'width': int(info.width), 'height': int(info.height),
                'capture_space': 'visible_desktop_physical_pixels'}

    def __init__(self, tk_root, root: Path, registry: Path | None = None,
                 data_root: Path | None = None):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root, self.project_root = tk_root, root.resolve()
        self.registry = registry or root / 'configs/candidates.json'
        self.data_root = data_root or root / 'data/live_sessions'
        self._screen_generation = 0
        self.detector = ReadyDetector()
        self.recognizer=LocalRecognizer.from_file(root/'configs/vision.json')
        self._observation=None;self._observation_time=0;self._assist_notice=''
        self._snapshot=None;self._analysis_results={};self._analysis_legal={};self._analysis_side=None
        self._snapshot_auto_blocked=False
        self._recognition_failure_frames=0
        self.specs = load_candidates(self.registry, root)
        self.info = None
        self.geometry = None
        self.image = None
        self._image_live = False
        self._image_time = None
        self.labels = None
        self.confidence = None
        self.controller = None
        self.adapter = None
        self.recorder = None
        self._session_mode = None
        self._session_candidate_id = None
        self._session_viewer = 'unknown'
        self.initial_verified = False
        self.monitoring = False
        self._window_items = []
        self._jobs = set()
        self._results = queue.Queue()
        self._generation = 0
        self._action_generation = 0
        self._cancel = threading.Event()
        self._closing = False
        self._piece_menu = None
        self._piece_menu_square = None
        self._manual_observation = None
        self._image_transform = (1.0, 0, 0)
        self._last_labels = None
        self._stable_count = 0
        self._legal_cache = None
        self._ack_deadline = None
        self._finish_pending = False
        self._precomputer = ReplyPrecomputer()
        self._precompute_context = None
        self._observation_signature = None
        self.root.title('揭棋实战评测助手')
        self.root.geometry('1200x860')
        self.root.minsize(980, 720)
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)
        self.root.bind('<Escape>', lambda _e: self._pause())
        self.root.bind('<F8>', lambda _e: self._pause())
        self._build()
        self.refresh_windows()
        self.root.after(100,self._check_local_services)
        self.root.after(80, self._drain)
        self.root.after(500, self._poll)

    def _build(self):
        tk, ttk = self.tk, self.ttk
        ttk.Style().theme_use('clam')
        self.root.configure(background='#edf0f4')
        top = ttk.Frame(self.root, padding=10); top.pack(fill='x')
        ttk.Label(top, text='揭棋实战评测', font=('Microsoft YaHei UI', 17, 'bold')).pack(side='left')
        ttk.Label(top, text='屏幕观察 · 候选模型 · 人工提示 / 两次点击', foreground='#566476').pack(side='left', padx=18)
        ttk.Button(top, text='暂停（F8 / Esc）', command=self._pause).pack(side='right')
        ttk.Button(top, text='刷新识别', command=self._refresh_recognition).pack(side='right',padx=(0,8))
        settings = ttk.LabelFrame(self.root, text='选择窗口 → 开始辅助', padding=8); settings.pack(fill='x', padx=10)
        self.target_var = tk.StringVar()
        self.target_combo = ttk.Combobox(settings, textvariable=self.target_var, state='readonly', width=45)
        self.target_combo.grid(row=0, column=0, columnspan=3, sticky='ew', padx=3, pady=3)
        self.target_combo.bind('<<ComboboxSelected>>', lambda _e: self._choose_window())
        ttk.Button(settings, text='刷新窗口', command=self.refresh_windows).grid(row=0, column=3, padx=3)
        ttk.Button(settings, text='开始辅助', command=self._start).grid(row=0, column=4, padx=3)
        ttk.Button(settings, text='继续辅助', command=self._resume).grid(row=0,column=5,padx=3)
        self.candidate_var = tk.StringVar(value=self.specs[0].label)
        self.candidate_combo = ttk.Combobox(settings, textvariable=self.candidate_var,
            values=[s.label for s in self.specs], state='readonly', width=22)
        self.candidate_combo.grid(row=1, column=0, sticky='w', padx=3)
        if self.specs:self.candidate_combo.current(0)
        self.mode_var = tk.StringVar(value='manual')
        self.viewer_var = tk.StringVar(value='auto')
        self.mode_controls=[ttk.Radiobutton(settings, text='人工提示', variable=self.mode_var, value='manual'),
                            ttk.Radiobutton(settings, text='自动点击', variable=self.mode_var, value='auto')]
        self.mode_controls[0].grid(row=1, column=1);self.mode_controls[1].grid(row=1, column=2)
        ttk.Label(settings, text='我方').grid(row=1, column=3, sticky='e')
        self.viewer_combo=ttk.Combobox(settings,textvariable=self.viewer_var,values=('auto','w','b'),state='readonly',width=8)
        self.viewer_combo.grid(row=1,column=4,sticky='w')
        self.viewer_combo.bind('<<ComboboxSelected>>',lambda _e:self._select_viewer())
        ttk.Label(settings, text='自动定位棋盘、接入任意局面、连续跟踪。阵营或轮次未知时先显示双边建议。', foreground='#677587').grid(row=2,column=0,columnspan=6,sticky='w',pady=(5,0))
        ttk.Button(settings,text='载入更新候选',command=self._reload_candidates).grid(row=1,column=5,padx=4)
        self.status_var = tk.StringVar(value='选择任意揭棋平台窗口，点击“开始辅助”；可从准备页、开局、中局或残局接入。')
        ttk.Label(self.root, textvariable=self.status_var, padding=(14,8), foreground='#275784').pack(fill='x')
        pane = ttk.Panedwindow(self.root, orient='horizontal'); pane.pack(fill='both',expand=True,padx=10,pady=(0,8))
        left = ttk.Frame(pane); right = ttk.Frame(pane); pane.add(left,weight=3); pane.add(right,weight=2)
        self.canvas = tk.Canvas(left, background='#253140', highlightthickness=0, width=580, height=600)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>', lambda _e:self._render())
        self.canvas.bind('<Button-1>', self._canvas_click)
        self.canvas.bind('<Motion>', self._canvas_motion)
        self.canvas.create_text(270,200,text='选择窗口 → 开始辅助\n助手会自动定位棋盘',fill='white',font=('Microsoft YaHei UI',14),justify='center')
        self.screen_var = tk.StringVar(value='尚未截屏')
        ttk.Label(left,textvariable=self.screen_var,wraplength=570).pack(fill='x',pady=5)
        play_shell=ttk.Frame(right)
        play_shell.pack(fill='both',expand=True)
        play_canvas=tk.Canvas(play_shell,highlightthickness=0,borderwidth=0)
        play_scroll=ttk.Scrollbar(play_shell,orient='vertical',command=play_canvas.yview)
        play_canvas.configure(yscrollcommand=play_scroll.set)
        play_scroll.pack(side='right',fill='y');play_canvas.pack(side='left',fill='both',expand=True)
        play=ttk.Frame(play_canvas,padding=10)
        play_window=play_canvas.create_window((0,0),window=play,anchor='nw')
        play.bind('<Configure>',lambda _e:play_canvas.configure(scrollregion=play_canvas.bbox('all')))
        play_canvas.bind('<Configure>',lambda event:play_canvas.itemconfigure(play_window,width=event.width))
        play_canvas.bind_all('<MouseWheel>',lambda event:play_canvas.yview_scroll(-1 if event.delta>0 else 1,'units'))
        self.phase_var=tk.StringVar(value='未开始会话')
        ttk.Label(play,textvariable=self.phase_var,font=('Microsoft YaHei UI',12,'bold')).pack(fill='x')
        self.hint_var=tk.StringVar(value='等待读取当前棋盘')
        ttk.Label(play,textvariable=self.hint_var,font=('Microsoft YaHei UI',17,'bold'),foreground='#9d3b25',wraplength=390).pack(fill='x',pady=15)
        actions=ttk.Frame(play); actions.pack(fill='x')
        self.side_buttons=[]
        for title,side in (('我方红方','w'),('我方黑方','b')):
            button=ttk.Button(actions,text=title,command=lambda s=side:self._choose_assistance_side(s))
            button.pack(side='left',expand=True,fill='x',padx=2);self.side_buttons.append(button)
        turns=ttk.Frame(play);turns.pack(fill='x',pady=4)
        self.turn_buttons=[]
        for title,side in (('当前红方走','w'),('当前黑方走','b')):
            button=ttk.Button(turns,text=title,command=lambda s=side:self._choose_analysis_turn(s))
            button.pack(side='left',expand=True,fill='x',padx=2);self.turn_buttons.append(button)
        self.analysis_warning_var=tk.StringVar()
        ttk.Label(play,textvariable=self.analysis_warning_var,wraplength=390,foreground='#8d5526').pack(fill='x',pady=4)
        self.snapshot_auto_button=ttk.Button(play,text='启用自动点击（本分段）',command=self._enable_snapshot_auto)
        self.snapshot_auto_button.pack(fill='x',pady=4)
        row=ttk.Frame(play);row.pack(fill='x')
        self.hint_button=ttk.Button(row,text='请求模型建议',command=self._request_hint)
        self.hint_button.pack(side='left',expand=True,fill='x',padx=(0,3))
        ttk.Button(row,text='执行建议（两次点击）',command=self._execute).pack(side='left',expand=True,fill='x')
        self.loop_var=tk.BooleanVar(value=True)
        self.precompute_var=tk.BooleanVar(value=True)
        ttk.Checkbutton(play,text='对手回合预计算应手',variable=self.precompute_var,
                        command=self._update_precompute).pack(anchor='w',pady=(8,0))
        ttk.Label(play,text='连续监测默认开启。在平台走棋后，助手会自动记录。\n如有棋子未识别，请点击左侧棋盘高亮 "?" 格子手动选择棋子。',wraplength=390,foreground='#677587').pack(fill='x',pady=8)
        resultrow=ttk.Frame(play);resultrow.pack(fill='x',pady=8)
        self.outcome_var=tk.StringVar(value='未知')
        ttk.Combobox(resultrow,textvariable=self.outcome_var,values=('未知','胜','和','负'),state='readonly',width=6).pack(side='left')
        ttk.Button(resultrow,text='记录赛果并结束',command=self._finish).pack(side='left',padx=5)
        ttk.Label(play,text='赛果由你核对终局页面；未知不会计作和棋。\nF8 / Esc 在助手有焦点时暂停；也可点顶部暂停。',foreground='#677587',wraplength=390).pack(fill='x')
        self.service_var=tk.StringVar(value='本地服务：正在检查 PaddleOCR / Qwen3-VL')
        ttk.Label(play,textvariable=self.service_var,wraplength=390,foreground='#566476').pack(fill='x',pady=8)
        self.footer=tk.StringVar(value='默认模型的所有输入仅来自我方已确认的棋盘观察。')
        ttk.Label(self.root,textvariable=self.footer,padding=(12,5),foreground='#566476').pack(fill='x')

    def _error(self, error, kind='operation'):
        self._cancel_precompute('error')
        self._action_generation=getattr(self,'_action_generation',0)+1
        message=str(error)
        self.status_var.set('需要处理：'+message)
        if self.recorder and self._session_is_active():
            try:self.recorder.append('failure',{'kind':kind,'detail':message})
            except Exception:self.footer.set('日志写入失败；已暂停，请检查磁盘。')
        if self.controller:
            try:self.controller.pause(message)
            except Exception:
                # Memory pause still takes effect when append-only storage fails.
                self.controller._stop.set()
                self.controller.phase,self.controller.reason='paused',message
        elif self._session_is_active():
            try:self.recorder.append('session_paused',{'reason':message})
            except Exception:self.footer.set('暂停已生效；事件写入失败，请检查记录目录。')
        self._cancel.set();self.loop_var.set(False);self.monitoring=False
        self._sync()

    def _handle_terminal_position(self,error:EngineTerminalPosition):
        """Pause suggestions when the rules referee adjudicates; verify the result on-platform."""
        self._cancel_precompute('terminal')
        self._action_generation=getattr(self,'_action_generation',0)+1
        viewer=self.controller.position.viewer if self.controller else 'w'
        outcome={'draw':'和','stm_loss':'负' if error.side_to_move==viewer else '胜',
                 'stm_win':'胜' if error.side_to_move==viewer else '负'}[error.judge]
        self._cancel.set();self.monitoring=False;self.loop_var.set(False)
        if self.controller:
            try:self.controller.pause('规则裁判已判定终局，等待核对平台赛果')
            except Exception:
                self.controller._stop.set()
                self.controller.phase,self.controller.reason='paused','规则终局等待平台确认'
        self.outcome_var.set(outcome)
        if self.recorder:
            try:self.recorder.append('rule_adjudication',{'judge':error.judge,
                'side_to_move':error.side_to_move,'legal_move_count':len(error.legal_moves),
                'platform_result_suggestion':outcome,'source':'local_rules_oracle'})
            except Exception:self.footer.set('规则终局提示无法写入事件日志。')
        self.status_var.set(f'规则裁判已判定本局结束（{error.judge}）。建议和点击已停止；请核对平台赛果后再结束。')
        self._sync()

    def _launch(self, name, work, done, kind='operation'):
        if name in self._jobs or self._closing:return
        self._jobs.add(name)
        generation=self._generation
        action_generation=getattr(self,'_action_generation',0)
        screen_generation=self._screen_generation
        controller=self.controller
        position_hash=controller.position.position_hash if controller else None
        info,geometry=self.info,self.geometry
        position_bound=name in {'hint','legal','confirm','execute','recognize','assist_sync',
                               'snapshot_sync','analysis','analysis_transition'}
        screen_bound=position_bound or name in {'capture','start'}
        def is_current():
            if generation!=self._generation:return False
            if screen_bound and (action_generation!=getattr(self,'_action_generation',0)
                    or screen_generation!=self._screen_generation
                    or info is not self.info or geometry is not self.geometry):return False
            if position_bound and controller is not self.controller:return False
            if position_bound and controller is None and name not in {'recognize','snapshot_sync','analysis','analysis_transition'}:return False
            if position_bound and controller is not None and controller.position.position_hash!=position_hash:return False
            return True
        def execute():
            try:
                value=work()
                if self._closing:
                    if name=='start':dispose_async_session(value)
                    return
                self._results.put((name,generation,done,value,None,kind,is_current))
            except Exception as error:
                if not self._closing:self._results.put((name,generation,done,None,error,kind,is_current))
        threading.Thread(target=execute,daemon=name!='start',name='live-'+name).start()

    def _drain(self):
        if self._closing:return
        try:self._drain_precompute()
        except Exception as error:self._error(error,'storage')
        while True:
            try:name,generation,done,value,error,kind,is_current=self._results.get_nowait()
            except queue.Empty:break
            self._jobs.discard(name)
            if name=='finish':self._finish_pending=False
            if not is_current():
                if name=='start' and value is not None:
                    dispose_async_session(value)
                continue
            try:
                if isinstance(error,EngineCancelled):continue
                if isinstance(error,EngineTerminalPosition):
                    self._handle_terminal_position(error)
                    continue
                if error is not None:self._error(error,kind)
                else:done(value)
            except Exception as exception:self._error(exception,kind)
        self.root.after(80,self._drain)

    def refresh_windows(self):
        try:
            self._window_items=[w for w in windows.list_windows() if '揭棋实战评测助手' not in w.title]
            self.target_combo['values']=[f'{w.hwnd} | {w.title}' for w in self._window_items]
            matches=[i for i,w in enumerate(self._window_items) if '天天象棋' in w.title]
            if matches and self.info is None:self.target_combo.current(matches[0]);self._choose_window()
        except Exception as error:self._error(error,'window')

    def _session_is_active(self):
        if self.controller is not None:
            return self.controller.phase != 'finished'
        recorder=getattr(self,'recorder',None)
        return recorder is not None and not recorder.finished

    def _choose_window(self):
        if self._session_is_active():
            self.status_var.set('请结束当前局后再更换窗口。');return
        if self._jobs.intersection({'start','capture','execute','confirm'}):
            self.status_var.set('屏幕操作正在进行，请稍后再更换窗口。');return
        index=self.target_combo.current()
        if index<0:return
        self._screen_generation += 1
        self.info=windows.get_window(self._window_items[index].hwnd)
        self._close_piece_menu()
        self.geometry = self.labels = self.confidence = self._observation = None
        self._frame_candidate = self._verified_pair = None
        self.capture()

    def capture(self):
        return self._capture_assistance()

    def _poll(self):
        if self._closing:return
        if self.monitoring and self.info is not None:self.capture()
        if self.controller and self.controller.phase=='awaiting_confirmation' and self._ack_deadline and time.monotonic()>self._ack_deadline:
            self._ack_deadline=None;self._error(RuntimeError('点击后未确认到落子，请核对平台实际棋盘并刷新识别，禁止盲目重试'),'execution')
        self.root.after(700,self._poll)

    def _unread_squares(self) -> tuple[str, ...]:
        obs = getattr(self, '_observation', None)
        if obs is not None and obs.scene == 'board' and obs.geometry is not None and not obs.complete:
            return tuple(obs.unread_squares)
        return ()

    def _unread_square_at(self, event):
        if self.image is None or self.geometry is None:
            return None
        unread = self._unread_squares()
        if not unread:
            return None
        scale, ox, oy = self._image_transform
        ix, iy = (event.x - ox) / scale, (event.y - oy) / scale
        if not (0 <= ix < self.image.width and 0 <= iy < self.image.height):
            return None
        return find_clickable_unread_square(self.geometry, unread, ix, iy)

    def _canvas_motion(self, event):
        hit = self._unread_square_at(event)
        self.canvas.configure(cursor='hand2' if hit else '')

    def _canvas_click(self, event):
        self._close_piece_menu()
        square = self._unread_square_at(event)
        if square is not None:
            self._open_piece_menu(square, event)

    def _close_piece_menu(self):
        menu = getattr(self, '_piece_menu', None)
        self._piece_menu = self._piece_menu_square = None
        if menu is not None:
            for action in ('unpost', 'destroy'):
                try:
                    getattr(menu, action)()
                except Exception:
                    pass

    def _open_piece_menu(self, square: str, event):
        tk = getattr(self, 'tk', None)
        if tk is None:
            import tkinter as tk
        menu = tk.Menu(self.canvas, tearoff=0)
        menu.add_command(label=f'选择 {square} 的棋子', state='disabled')
        menu.add_separator()
        prefer_red = unread_square_color_hint(self._observation, square)
        for entry in build_piece_menu_items(square, prefer_red=prefer_red):
            if entry['type'] == 'separator':
                menu.add_separator()
            else:
                menu.add_command(label=entry['label'],
                    command=lambda code=entry['code']: self._apply_manual_square(square, code))
        self._piece_menu = menu
        self._piece_menu_square = square
        x_root = getattr(event, 'x_root', None)
        y_root = getattr(event, 'y_root', None)
        if x_root is None:
            x_root = self.canvas.winfo_rootx() + event.x
        if y_root is None:
            y_root = self.canvas.winfo_rooty() + event.y
        try:
            menu.tk_popup(int(x_root), int(y_root))
        finally:
            if self._piece_menu is menu:
                menu.grab_release()
        return menu

    def _apply_manual_square(self, square: str, label: str):
        self._close_piece_menu()
        obs = getattr(self, '_observation', None)
        if obs is None or obs.scene != 'board' or obs.geometry is None:
            return False
        if hasattr(self, 'recognizer') and hasattr(self.recognizer, 'register_manual_square'):
            updated, pixel_hash = self.recognizer.register_manual_square(self.image, obs, square, label)
        else:
            updated, pixel_hash = apply_manual_square_to_observation(obs, square, label), None
        if getattr(self, 'recorder', None) and self._session_is_active():
            try:
                self.recorder.append('manual_square_selected', {
                    'square': square, 'label': label, 'source': 'manual_board_select', 'pixel_hash': pixel_hash,
                })
            except Exception as error:
                self._error(error, 'storage')
                return False
        if updated.complete:
            self._assist_notice = f'已手动确认 {square}，正在核对棋盘并更新建议'
        else:
            self._assist_notice = (f'已手动确认 {square}，还有 {len(updated.unread_squares)} 格未识别，'
                                   '请继续点击左侧棋盘高亮 "?" 格子手动选择棋子')
        self._manual_observation = updated
        try:
            self._assistance_observed(updated)
        finally:
            self._manual_observation = None
        return True

    def _start(self):
        if 'start' in self._jobs:
            self.status_var.set('会话正在准备，请稍候。');return
        if self._session_is_active():self.status_var.set('当前局尚未结束。');return
        if self.info is None:self.status_var.set('请先选择平台窗口。');return
        if not self.specs or not self._window_items:
            self.status_var.set('请刷新窗口并载入至少一个经过验证的候选。');return
        index=self.candidate_combo.current();spec=self.specs[max(0,index)]
        mode=self.mode_var.get()
        viewer='unknown'
        expected=self.info
        geometry=self.geometry
        detector=self.detector
        self._cancel_precompute('new_session')
        self._close_piece_menu()
        if hasattr(self,'recognizer') and hasattr(self.recognizer,'reset_cache'):
            self.recognizer.reset_cache()
        self._observation=self._verified_pair=self._frame_candidate=self._pending_visual=None
        self._refresh_observation_pending=False
        self._generation+=1;self._cancel=threading.Event();self.initial_verified=False
        self._ack_deadline=None;self._legal_cache=None
        self._observation_signature=None
        self._recognition_failure_frames=0;self._assist_notice='正在读取当前平台画面'
        self._snapshot=None;self._analysis_results={};self._analysis_legal={};self._snapshot_auto_blocked=False
        self.status_var.set('正在截取当前窗口、核对模型并启动辅助。')
        generation=self._generation;action_generation=getattr(self,'_action_generation',0)
        def preview(frame):
            self.image=frame;self._image_live=True;self._image_time=time.monotonic()
            self.screen_var.set('已截取当前窗口，正在加载引擎并准备识别…');self._render()
        def work():
            current=windows.get_window(expected.hwnd)
            frame=windows.capture_window(expected.hwnd)
            if hasattr(self,'recognizer'):
                self._results.put(('start_preview',generation,preview,frame,None,'recognition',
                    lambda:generation==self._generation and action_generation==getattr(self,'_action_generation',0)
                        and self.info is expected and not self._closing))
            ready=detector.detect(frame)
            adapter=EngineAdapter(spec,self.project_root)
            try:
                metadata={'application_version':__version__,'source_sha256':source_identity(self.project_root),
                    'candidate':spec.fingerprint(),'mode':mode,'viewer':viewer,'platform':'screen_selected',
                    'rules':'skyrule_Jieqi',
                    'entry_scene':'ready' if ready>=.90 else 'unclassified',
                    'recognition_config':'local_paddleocr_qwen3vl',
                    'window':self.safe_window_metadata(current),'geometry':None}
                recorder=SessionRecorder(self.data_root,metadata)
                return adapter,recorder,mode,viewer,spec.id,current,frame
            except Exception:adapter.close();raise
        def done(value):
            if self.info is not expected or self.geometry is not geometry:
                dispose_async_session(value)
                self.status_var.set('准备期间窗口或棋盘已改变，本次会话未激活，请重试。');return
            self.adapter,self.recorder,mode,viewer,candidate_id,current,frame=value
            self._session_mode,self._session_candidate_id=mode,candidate_id
            self._session_viewer=viewer
            self.viewer_var.set('auto')
            self.controller=None
            self._set_session_controls(True)
            self.monitoring=True
            if hasattr(self,'loop_var'):self.loop_var.set(True)
            if hasattr(self,'recognizer'):
                self.geometry=None;self._screen_generation+=1
                self.info=current;self.image=frame;self._image_live=True;self._image_time=time.monotonic()
                self._last_labels=None;self._stable_count=0
                self._render()
            self.status_var.set('辅助已开启：正在自动定位棋盘并同步；阵营不明确时确认一次红黑即可。')
            self._sync()
            if hasattr(self,'recognizer'):self.capture()
        self._launch('start',work,done,'model')

    def _select_viewer(self):
        viewer=self.viewer_var.get()
        if viewer not in {'w','b'} or not self._session_is_active():return
        if 'start' in self._jobs:
            self.status_var.set('正在准备或核对棋盘，请稍候再确认阵营。');return
        if self.controller is not None:return
        self._confirm_viewer(viewer,source='manual',confidence=1.0,evidence={})
        if hasattr(self,'recognizer'):
            self._last_labels=None;self._stable_count=0
            self._assist_notice='我方阵营已确认，正在同步当前棋盘；轮次未知时可选择当前红方走或黑方走'
            self.status_var.set(self._assist_notice);self.capture();return
        self.status_var.set('阵营已确认，请同步当前棋盘。')

    def _confirm_viewer(self, viewer, *, source, confidence, evidence):
        if viewer not in {'w','b'} or not .90 <= confidence <= 1.0:
            raise ValueError('阵营必须明确为红方或黑方')
        if self.controller is not None:
            if self.controller.position.viewer != viewer:
                raise RuntimeError('当前会话阵营已冻结，不能直接更改')
            return
        if getattr(self,'_snapshot',None) is not None and getattr(self,'_session_viewer','unknown') in {'w','b'}:
            if self._session_viewer!=viewer:
                raise RuntimeError('当前会话阵营已冻结，不能直接更改')
            return
        self.recorder.append('viewer_identified', {'viewer':viewer,'confidence':confidence,
            'source':source,'evidence':evidence if isinstance(evidence,dict) else {}})
        self._session_viewer=viewer
        self.viewer_var.set(viewer)
        if getattr(self,'_snapshot',None) is not None:
            if self._snapshot.turn is None:
                # Selecting our side does not change this public position or
                # its turn. Reuse our completed/running search; stop the other.
                if 'analysis' in self._jobs and getattr(self,'_analysis_side',None)!=viewer:
                    self._action_generation+=1;self._cancel.set();self._cancel=threading.Event()
                self._analysis_results={side:result for side,result in self._analysis_results.items() if side==viewer}
            else:self._invalidate_analysis()
            self._promote_analysis()
            self._set_session_controls(True);self._sync()
            return
        self.controller=LiveController(ObservedPosition.initial(viewer),self._session_candidate_id,
                                       self._session_mode,self.recorder)
        self.controller.pause('Viewer identified; verify initial position')
        self._set_session_controls(True)
        self._sync()

    def _apply_viewer_detection(self, detection, frame):
        if detection.viewer not in {'w','b'} or not .90 <= detection.confidence <= 1.0:
            self._pause()
            self.status_var.set('未读到明确阵营标记，已暂停。请在“我方”选 w=红方 / b=黑方，再继续辅助。')
            return False
        evidence=dict(detection.evidence or {})
        evidence['method']=detection.source
        if frame is not None:
            box=evidence.get('box')
            regions=evidence.get('regions')
            if regions and self.recorder:
                from PIL import Image
                strips=[frame.crop(tuple(region)) for region in regions]
                crop=Image.new('RGB',(max(strip.width for strip in strips),sum(strip.height for strip in strips)),(0,0,0))
                offset=0
                for strip in strips:
                    crop.paste(strip,(0,offset));offset+=strip.height
                evidence['frame']=self.recorder.save_frame(crop,label='viewer-borders')
                evidence['frame_layout']='stacked_border_strips'
            elif box and len(box)==4 and self.recorder:
                crop=frame.crop(tuple(box))
                saved=self.recorder.save_frame(crop,label='viewer-marker')
                evidence['frame']=saved
                evidence['client_box']=list(box)
                evidence['box']=[0,0,crop.width,crop.height]
            else:
                saved=self._save_evidence('viewer',frame)
                if saved:evidence['frame']=saved
        self._confirm_viewer(detection.viewer,source='platform',confidence=detection.confidence,
                             evidence=evidence)
        self.status_var.set(('已自动识别我方为红方。' if detection.viewer=='w' else '已自动识别我方为黑方。')+
                            '正在同步当前棋盘。')
        return True

    def _reload_candidates(self):
        if self._session_is_active():
            self.status_var.set('当前局模型已冻结，请结束当前局后再载入候选。');return
        if 'reload_candidates' in self._jobs:return
        path=self.registry;root=self.project_root
        self.status_var.set('正在核对候选配置及文件指纹。')
        def done(specs):
            if not specs:return
            self.specs=list(specs);self.candidate_combo['values']=[s.label for s in specs]
            self.candidate_combo.current(0)
            self.status_var.set(f'已载入 {len(specs)} 个已验证候选；新选择只应用到下一局。')
        self._launch('reload_candidates',lambda:load_candidates(path,root),done,'model')

    def _request_hint(self):
        if getattr(self,'_snapshot',None) is not None:
            if 'analysis' not in self._jobs and self.monitoring:
                self._invalidate_analysis()
            self._request_analysis();return
        if 'hint' in self._jobs or getattr(self,'_finish_pending',False):return
        if not self.controller or not self.adapter or not self.initial_verified:
            self.status_var.set('请先启动记录、确认阵营并同步当前棋盘。');return
        if self.controller.phase in ('paused','finished','awaiting_confirmation'):
            self.status_var.set('请先恢复或确认上次实际落子。');return
        if self.controller.phase != 'waiting_our_turn':
            self.status_var.set('当前不是可请求我方建议的回合。');return
        if self.controller.suggestion is not None:
            self.status_var.set('当前局面已有未执行的建议；请先执行或确认实际走法。');return
        if self.controller.requires_reconciliation:
            self.status_var.set('上一手操作尚未核对，请先核对平台棋盘并刷新识别。');return
        position=self.controller.position
        if position.side_to_move!=position.viewer:self.status_var.set('当前为对手回合，请先确认对手走法。');return
        cached=self._take_precomputed(position)
        adapter=self.adapter;self._cancel=threading.Event();cancel=self._cancel
        controller=self.controller
        requested_at=time.monotonic()
        self.status_var.set('正在计算'+('红方' if position.side_to_move=='w' else '黑方')+'建议；可随时暂停。')
        def work():
            started=time.monotonic()
            if cached is not None:
                # Recheck actual assets and the now-confirmed position before
                # publishing a speculative result through the normal controller.
                adapter.spec.fingerprint()
                legal=adapter.legal_moves(position)
                suggestion=cached if cached.move in legal else None
            else:suggestion=None
            if suggestion is None:
                suggestion=adapter.suggest(position,cancel_event=cancel)
                legal=suggestion.info['legal_moves']
            return suggestion,legal,(time.monotonic()-started)*1000
        def done(value):
            suggestion,legal,total_ms=value
            if (cancel.is_set() or controller is not self.controller
                    or controller.position.position_hash!=position.position_hash
                    or controller.phase in ('paused','finished','awaiting_confirmation')):return
            controller.set_suggestion(suggestion,legal)
            self._legal_cache=(position.position_hash,legal)
            self.recorder.append('decision_timing',{'position_hash':position.position_hash,'total_request_ms':total_ms,
                'model_ms':suggestion.elapsed_ms,'precomputed':suggestion is cached,
                **self._hint_timing(position,requested_at)})
            self.status_var.set('建议已就绪。请在平台走棋，助手会自动记录实际落子。')
            self._sync()
            if self.controller.mode=='auto' and self.loop_var.get():self._execute()
        self._launch('hint',work,done,'model')

    def _execute(self):
        if getattr(self,'_snapshot_auto_blocked',False):
            self.status_var.set('当前分段仅提供人工提示；确认阵营和轮次后可重新启用自动点击');return
        if self._finish_pending:return
        if 'execute' in self._jobs:
            self.status_var.set('自动点击仍在处理，请稍候。');return
        if not self.controller or not self.controller.suggestion:self.status_var.set('没有可执行建议。');return
        if self.controller.mode!='auto':self.status_var.set('本局为人工模式；你在平台执行即可。');return
        if not self.geometry or self.info is None:self.status_var.set('请先选择窗口并等待棋盘定位。');return
        controller=self.controller;expected=self.info;geometry=self.geometry;position=controller.position
        suggested_move=controller.suggestion.move
        self._cancel=threading.Event();cancel=self._cancel
        def work():
            if cancel.is_set() or controller is not self.controller or self.geometry is not geometry:
                raise EngineCancelled('Execution cancelled before focus')
            windows.focus_window(expected.hwnd)
            frame=windows.capture_window(expected.hwnd)
            observed=self.recognizer.observe(frame,geometry=geometry,allow_vlm=False)
            if window_bounds(windows.get_window(expected.hwnd))!=window_bounds(expected):return False
            if not observed.complete or observed.geometry.red_bottom!=geometry.red_bottom:return False
            actual=observed.geometry
            if max(abs(getattr(actual,key)-getattr(geometry,key)) for key in ('left','top','right','bottom'))>2:return False
            if tuple(observed.board)!=position.board or min(observed.confidence)<BOARD_CONFIDENCE_THRESHOLD:return False
            if self.geometry is not geometry or self.info is not expected:raise EngineCancelled('Geometry changed')
            controller.execute(geometry,_ClickPort(expected),cancel,
                expected_position_hash=position.position_hash,expected_move=suggested_move)
            return True
        def done(value):
            if value is False:
                self._assist_notice='执行前画面未核对通过，等待重新识别'
                self.status_var.set(self._assist_notice);self._sync();return
            self._ack_deadline=time.monotonic()+8
            self.status_var.set('两次点击已发送，等待屏幕落子确认；不会重复执行。');self._sync()
        self._launch('execute',work,done,'execution')

    def _save_evidence(self,label,frame=None,geometry=None):
        if not self.recorder:return None
        if frame is None and not self._image_live:return None
        image=frame or self.image
        if image is None:return None
        if label=='result':
            w,h=image.size
            image=image.crop((0,int(h*.18),w,int(h*.87)))
        elif geometry or self.geometry:
            g=geometry or self.geometry;margin=min(g.file_spacing,g.rank_spacing)*0.5
            image=image.crop((max(0,int(g.left-margin)),max(0,int(g.top-margin)),
                min(image.width,int(g.right+margin)),min(image.height,int(g.bottom+margin))))
        else:
            # Preserve the central board area, omitting the header/avatar bands.
            w,h=image.size;image=image.crop((0,int(h*.20),w,int(h*.87)))
        return self.recorder.save_frame(image,label=label)

    def _confirm_transition(self,before,move,reveal,captured,source):
        adapter=self.adapter;expected=self.info;controller=self.controller
        geometry=self.geometry
        recorder=self.recorder;generation=self._generation
        observation=getattr(self,'_observation',None)
        verified=self._verified_analysis_frame(observation) if source=='vision' else None
        def work():
            if generation!=self._generation or controller is not self.controller or recorder is not self.recorder:
                raise EngineCancelled('Stale move confirmation')
            legal=adapter.legal_moves(before)
            frame=verified if verified is not None else (windows.capture_window(expected.hwnd) if expected else None)
            if source=='vision':
                if frame is None or geometry is None or expected is None:
                    raise RuntimeError('屏幕确认需要当前窗口和棋盘位置')
                observed=observation if verified is not None else self.recognizer.observe(frame,geometry=geometry,allow_vlm=False)
                if window_bounds(windows.get_window(expected.hwnd))!=window_bounds(expected):return None
                if not observed.complete or observed.geometry.red_bottom!=geometry.red_bottom:return None
                if infer_transition(before,observed.board,legal,observed.confidence)!=(move,reveal):return None
            return legal,frame
        def done(value):
            if verified is not None and self._verified_analysis_frame(observation) is None:value=None
            if value is None:
                self._assist_notice='画面已变化，等待清晰画面后继续核对'
                self._last_labels=None;self._stable_count=0
                self.status_var.set(self._assist_notice);return
            legal,frame=value
            if (controller is not self.controller or recorder is not self.recorder
                    or self.controller.position.position_hash!=before.position_hash):return
            evidence=self._save_evidence('move',frame,geometry=geometry)
            self.controller.confirm_move(move,legal_moves=legal,revealed=reveal,captured=captured,
                                         evidence={'source':source,'frame':evidence})
            if verified is not None:self._mark_position_ready(observation)
            self.initial_verified=True
            self._legal_cache=None;self._ack_deadline=None;self._last_labels=None;self._stable_count=0
            self.status_var.set('已记录实际走法 '+move+
                ('。当前已暂停，请核对棋盘后恢复监测。' if self.controller.phase=='paused'
                 else '；暗吃身份未看到时保持未知。'));self._sync()
            if (hasattr(self,'recognizer') and self.monitoring and self.loop_var.get()
                    and self.controller.phase=='waiting_our_turn'):self._request_hint()
        self._launch('confirm',work,done,'rules')

    def _try_observed_transition(self,labels,confidence):
        if 'confirm' in self._jobs or 'legal' in self._jobs:return
        position=self.controller.position
        if not self._legal_cache or self._legal_cache[0]!=position.position_hash:
            adapter=self.adapter
            def done(legal):
                if self.controller.position.position_hash==position.position_hash:
                    self._legal_cache=(position.position_hash,legal)
                    observation=getattr(self,'_observation',None)
                    if hasattr(self,'recognizer') and self._verified_analysis_frame(observation) is not None:
                        self._try_observed_transition(observation.board,observation.confidence)
            self._launch('legal',lambda:adapter.legal_moves(position),done,'rules');return
        found=infer_transition(position,labels,self._legal_cache[1],confidence)
        if found:self._confirm_transition(position,found[0],found[1],None,'vision')
        else:self._begin_snapshot(self._observation)

    def _pause(self):
        self._close_piece_menu()
        self._cancel_precompute('pause')
        self._verified_pair=None;self._frame_candidate=None;self._pending_visual=None
        self._pending_position_at=None
        self._vision_epoch=getattr(self,'_vision_epoch',0)+1
        self._action_generation=getattr(self,'_action_generation',0)+1
        self._cancel.set();self.loop_var.set(False);self.monitoring=False
        if self.controller:
            try:self.controller.pause('User pause')
            except Exception:
                self.controller._stop.set()
                self.controller.phase,self.controller.reason='paused','User pause; event write failed'
        elif self._session_is_active():
            try:self.recorder.append('session_paused',{'reason':'Viewer unresolved or user pause'})
            except Exception:self.footer.set('暂停已生效；事件写入失败，请检查记录目录。')
        self.status_var.set('已暂停。核对平台棋盘后可继续辅助，不会自动重发点击。');self._sync()

    def _resume(self):
        if getattr(self,'_jobs',set()).intersection({'confirm','assist_sync','snapshot_sync','analysis_transition'}):
            self.status_var.set('请等待落子确认或棋盘同步完成后再继续辅助。');return
        if self.controller is None and self._session_is_active():
            try:self.recorder.append('session_running',{'reason':'Waiting for viewer identification'})
            except Exception:
                self._error(RuntimeError('无法写入恢复监测事件'),'storage')
                return
            self._action_generation=getattr(self,'_action_generation',0)+1;self._cancel.set()
            self._cancel=threading.Event();self.monitoring=True;self.loop_var.set(True)
            self.status_var.set('正在读取当前棋盘；我方阵营未知时先显示双边建议。')
            self._sync()
            return
        if self.controller:
            if self.controller.requires_reconciliation:
                self.status_var.set('此局面存在未确认的点击尝试。请先核对平台棋盘，必要时结束本局并重新接入。')
                return
            try:
                self.controller.resume()
                # Never clear a token still owned by cancelled background work.
                self._action_generation=getattr(self,'_action_generation',0)+1;self._cancel.set()
                self._cancel=threading.Event()
                self.loop_var.set(True)
                self.monitoring=True;self._sync()
            except Exception as error:self._error(error)

    def _finish(self):
        if not self.recorder:
            self.status_var.set('\u6ca1\u6709\u6b63\u5728\u8bb0\u5f55\u7684\u4f1a\u8bdd\u3002')
            return
        self._cancel_precompute('finish')
        if (self.controller and self.controller.phase == 'finished') or (not self.controller and self.recorder.finished):
            return
        if not self.controller and getattr(self,'_session_viewer','unknown') not in {'w','b'} and self.outcome_var.get()!='未知':
            self.status_var.set('阵营尚未确认。可将赛果保留“未知”并结束记录。')
            return
        if (hasattr(self,'recognizer') and not self._finish_pending
                and self._jobs.intersection({'capture','recognize','assist_sync','snapshot_sync','analysis','analysis_transition'})
                and not self._jobs.intersection({'execute','confirm','hint'})):
            self.monitoring=False;self.loop_var.set(False);self._cancel.set();self._action_generation+=1
            self.status_var.set('正在停止识别并保存本局…')
            self.root.after(200,self._finish)
            return
        if self._finish_pending or self._jobs.intersection({'execute','confirm','start','hint','observation'}):
            self.status_var.set('\u8bf7\u7b49\u5f85\u6216\u53d6\u6d88\u5f53\u524d\u4efb\u52a1\u5e76\u786e\u8ba4\u5c40\u9762\u540e\u518d\u7ed3\u675f\u672c\u5c40\u3002')
            return
        if 'capture' in self._jobs:
            self.status_var.set('\u7b49\u5f85\u5f53\u524d\u622a\u56fe\u5b8c\u6210\uff1b\u8bf7\u518d\u6838\u5bf9\u5e76\u8bb0\u5f55\u7ed3\u5c40\u3002')
            return
        controller, recorder, expected = self.controller, self.recorder, self.info
        action_generation=getattr(self,'_action_generation',0)
        position_hash=controller.position.position_hash if controller else None
        previous_monitoring,previous_loop=self.monitoring,self.loop_var.get()
        outcome = {'胜':'win', '和':'draw', '负':'loss', '未知':'unknown'}[self.outcome_var.get()]
        # Tk runs timers while a messagebox is open. Suspend automation before
        # asking for a result, and preserve an intervening explicit pause.
        self._finish_pending = True
        self.monitoring=False;self.loop_var.set(False)
        def context_current():
            return (action_generation==getattr(self,'_action_generation',0)
                and controller is self.controller and recorder is self.recorder
                and expected is self.info and (controller is None or controller.position.position_hash==position_hash))
        accepted=False
        try:
            if outcome=='unknown':accepted=True
            else:
                from tkinter import messagebox
                accepted=messagebox.askyesno('确认平台赛果',
                    f'请确认平台判定为“{self.outcome_var.get()}”，再保存最新屏幕证据。',parent=self.root)
        finally:
            if not accepted or not context_current():
                self._finish_pending=False
                if context_current():
                    self.monitoring=previous_monitoring;self.loop_var.set(previous_loop)
        if not accepted or not context_current():return
        self._cancel.set()
        def work():
            frame = windows.capture_window(expected.hwnd) if expected else None
            evidence = self._save_evidence('result', frame) if frame is not None else None
            return evidence
        def done(evidence):
            self._finish_pending = False
            if controller is not self.controller or recorder is not self.recorder:
                return
            if self._jobs.intersection({'execute','confirm','hint'}):
                raise RuntimeError('\u5bf9\u5c40\u64cd\u4f5c\u4ecd\u5728\u6267\u884c\uff0c\u7ed3\u675f\u8bb0\u5f55\u5df2\u53d6\u6d88\u3002\u8bf7\u6838\u5bf9\u540e\u91cd\u8bd5\u3002')
            if outcome != 'unknown':
                recorder.append('outcome_confirmed', {'outcome': outcome, 'source': 'human', 'evidence': evidence})
            recorder.finish(outcome=outcome, status='completed', source='human', evidence=evidence)
            recorder.close()
            if controller:controller.finish()
            self._set_session_controls(False)
            adapter = self.adapter; self.adapter = None
            if adapter: threading.Thread(target=adapter.close, daemon=True).start()
            self._generation += 1
            self.status_var.set('\u672c\u5c40\u5df2\u4fdd\u5b58\u3002\u672a\u77e5\u8d5b\u679c\u5355\u5217\uff1b\u4e0b\u4e00\u5c40\u9700\u91cd\u65b0\u542f\u52a8\u8bb0\u5f55\u3002'); self._sync()
        self._launch('finish', work, done, 'storage')

    def _sync(self):
        self._update_precompute()
        if self._sync_assistance():return
        if not self.controller:
            if hasattr(self,'hint_button'):self.hint_button.configure(state='disabled')
            if self.recorder:
                self.phase_var.set('等待识别我方阵营' if self._session_is_active() else '会话已结束')
                self.hint_var.set('进入棋局后自动识别；无明确标记时请确认红/黑' if self._session_is_active()
                                  else '可启动下一局记录')
            return
        p=self.controller.position
        self.phase_var.set(f'{self.controller.phase}　我方 {p.viewer} / 当前 {p.side_to_move}　{len(p.history)} 半回合')
        if self.controller.suggestion:
            s=self.controller.suggestion
            self.hint_var.set(f'{s.move[:2]} → {s.move[2:]}\n{s.elapsed_ms:.0f} ms')
        elif not self.initial_verified:self.hint_var.set('请同步当前棋盘')
        elif self.controller.phase=='paused':self.hint_var.set('已暂停：'+self.controller.reason)
        elif getattr(self,'labels',None) and '?' in self.labels:
            self.hint_var.set(f'棋盘识别未完成（{self.labels.count("?")}/90 格未知）\n请点击左侧棋盘高亮 "?" 格子手动选择棋子')
        else:self.hint_var.set('等待我方建议' if p.viewer==p.side_to_move else '等待对手实际走法')
        if hasattr(self,'hint_button'):
            can_request=(self.controller.phase=='waiting_our_turn'
                and self.controller.suggestion is None and not self.controller.requires_reconciliation
                and self.initial_verified)
            self.hint_button.configure(state='normal' if can_request else 'disabled')
        self._render()


    def _set_session_controls(self,active:bool):
        self.candidate_combo.configure(state='disabled' if active else 'readonly')
        unresolved=active and self.controller is None and getattr(self,'_session_viewer','unknown')=='unknown'
        self.viewer_combo.configure(state='readonly' if not active or unresolved else 'disabled')
        for widget in self.mode_controls:widget.configure(state='disabled' if active else 'normal')

    def _render(self):
        if not hasattr(self,'canvas') or self.image is None:return
        from PIL import Image, ImageTk
        canvas=self.canvas;w=max(1,canvas.winfo_width());h=max(1,canvas.winfo_height())
        banner_height = 44 if self._unread_squares() and h > 44 else 0
        scale=min(w/self.image.width,(h-banner_height)/self.image.height)
        width,height=max(1,int(self.image.width*scale)),max(1,int(self.image.height*scale))
        ox,oy=(w-width)//2,banner_height+(h-banner_height-height)//2
        self._image_transform=scale,ox,oy
        self._photo=ImageTk.PhotoImage(self.image.resize((width,height),Image.Resampling.LANCZOS))
        canvas.delete('all');canvas.create_image(ox,oy,image=self._photo,anchor='nw')
        if self.geometry:
            g=self.geometry
            for row in range(10):
                for col in range(9):
                    square=chr(97+col)+str(row);x,y=g.point(square)
                    px,py=ox+x*scale,oy+y*scale
                    color='#50d7e5'
                    canvas.create_oval(px-2,py-2,px+2,py+2,fill=color,outline='')
                    if col in (0,8):canvas.create_text(px,py-9,text=square,fill=color,font=('Arial',8,'bold'))
            self._render_unread_guides(scale,ox,oy)
            self._render_hint_arrows(scale,ox,oy)

    def _render_unread_guides(self, scale, ox, oy):
        unread = self._unread_squares()
        if not unread or self.geometry is None:
            return
        canvas = self.canvas
        spacing = min(self.geometry.file_spacing, self.geometry.rank_spacing)
        radius = max(12.0, spacing * 0.42 * scale)
        r_badge = max(9.0, min(14.0, radius * 0.48))
        for square in unread:
            image_x, image_y = self.geometry.point(square)
            px, py = ox + image_x * scale, oy + image_y * scale
            tag = f'unread-{square}'
            canvas.create_oval(px-radius-2, py-radius-2, px+radius+2, py+radius+2,
                outline='#ffffff', width=5, tags=('unread-guide', 'unread-halo', tag))
            canvas.create_oval(px-radius, py-radius, px+radius, py+radius,
                outline='#ff6f00', width=3, tags=('unread-guide', 'unread-ring', tag))
            badge_tags = ('unread-guide', 'unread-badge', tag)
            canvas.create_oval(px-r_badge, py-r_badge, px+r_badge, py+r_badge,
                fill='#ff6f00', outline='#ffffff', width=1.5, tags=badge_tags)
            canvas.create_text(px, py, text='?', fill='#ffffff',
                font=('Arial', -round(r_badge * 1.5), 'bold'), tags=badge_tags)
        banner = f'点击高亮 "?" 格子手动选择棋子（未识别 {len(unread)} 格）'
        center = canvas.winfo_width() / 2
        font_size = max(10, min(16, int((2 * center - 36) / len(banner))))
        half_width = min(center - 4, len(banner) * font_size / 2 + 12)
        canvas.create_rectangle(center-half_width, 6, center+half_width, 38,
            fill='#2b1d0e', outline='#ff9800', width=2, tags=('unread-banner',))
        canvas.create_text(center, 22, text=banner, fill='#ffffff',
            font=('Microsoft YaHei UI', -font_size, 'bold'), tags=('unread-banner',))

    def _render_hint_arrows(self,scale,ox,oy):
        pending=getattr(self,'_snapshot',None)
        controller=self.controller
        position=pending.position if pending else controller.position if controller else None
        if position is None:return
        if pending and not self.monitoring:return
        if hasattr(self,'recognizer'):
            observation=getattr(self,'_observation',None)
            if (not getattr(self,'_image_live',False) or not observation or not observation.complete
                    or observation.board!=position.board):return
            # A fresh screenshot is displayed before its asynchronous read
            # completes. Do not overlay advice from the preceding frame.
            image_time=getattr(self,'_image_time',None)
            if image_time is not None and getattr(self,'_observation_time',0)<image_time:return
            capture_id=getattr(self,'_image_capture_id',None)
            if capture_id is not None and observation.evidence.get('capture',{}).get('id')!=capture_id:return
        hints=[]
        if pending:
            results=getattr(self,'_analysis_results',{})
            viewer=getattr(self,'_session_viewer','unknown')
            for side,color in (('w','#e53935'),('b','#253140')):
                if viewer in {'w','b'} and side!=viewer:continue
                suggestion=results.get(side,{}).get('suggestion')
                if suggestion and suggestion.position_hash==pending.for_side(side).position_hash:
                    hints.append((suggestion.move,side,color))
        elif controller.suggestion and controller.suggestion.position_hash==position.position_hash:
            hints.append((controller.suggestion.move,position.side_to_move,'#1bff7a'))
        opposite=(len(hints)==2 and hints[0][0][:2]==hints[1][0][2:]
                  and hints[0][0][2:]==hints[1][0][:2])
        drawings=[]
        for move,side,color in hints:
            a,b=self.geometry.point(move[:2]),self.geometry.point(move[2:])
            x1,y1=ox+a[0]*scale,oy+a[1]*scale
            x2,y2=ox+b[0]*scale,oy+b[1]*scale
            dx,dy=x2-x1,y2-y1
            length=(dx*dx+dy*dy)**.5
            nx,ny=-dy/length,dx/length
            offset=5 if opposite else 0
            coords=(x1+nx*offset,y1+ny*offset,x2+nx*offset,y2+ny*offset)
            drawings.append((coords,side,color))
        canvas=self.canvas
        # White borders keep the black-side arrow legible on dark pieces.
        for coords,side,color in drawings:
            canvas.create_line(*coords,fill='#ffffff',width=8,arrow='last',
                arrowshape=(16,20,9),tags=('hint-halo',))
        for coords,side,color in drawings:
            canvas.create_line(*coords,fill=color,width=4,arrow='last',
                arrowshape=(14,18,7),tags=('hint-arrow','hint-'+side))

    def _on_close(self):
        self._close_piece_menu()
        self._cancel_precompute('application_closing')
        self._closing=True;self._cancel.set();self.monitoring=False
        if hasattr(self.root,'tk'):
            for timer in self.root.tk.call('after','info'):
                try:self.root.after_cancel(timer)
                except Exception:pass
        if self.controller:
            try:self.controller.pause('Application closing')
            except Exception:pass
        if self.recorder:
            try:self.recorder.close(status='interrupted')
            except Exception:pass
        if self.adapter:self.adapter.close()
        precomputer=getattr(self,'_precomputer',None)
        if precomputer is not None:precomputer.close()
        while True:
            try:name,_generation,_done,value,_error,_kind,_is_current=self._results.get_nowait()
            except queue.Empty:break
            if name=='start' and value is not None:dispose_async_session(value)
        self.root.destroy()


def run(root: Path, registry: Path | None = None, data_root: Path | None = None):
    windows.enable_dpi_awareness()
    import tkinter as tk
    window=tk.Tk()
    EvaluationApp(window,root,registry,data_root)
    window.mainloop()
