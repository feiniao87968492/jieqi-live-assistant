"""Local desktop control panel; model work never runs on Tk's UI thread."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import queue
import threading
import time

from . import __version__
from .candidates import load_candidates
from .controller import LiveController, ControllerError
from .contracts import BOARD_CONFIDENCE_THRESHOLD
from .engine_adapter import EngineAdapter, EngineCancelled, EngineTerminalPosition
from .geometry import BoardGeometry
from .observed_state import ObservedPosition
from .perception import infer_transition, is_initial_board
from .recording import SessionRecorder
from .reporting import summarize_sessions, export_summary
from .vision import ReadyDetector, PieceTemplateBank, ViewerDetector, BoardOrientationDetector
from .recognition import LocalRecognizer
from .assistant_flow import AssistanceWorkflow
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
    def profile_identity(info):
        """Share calibrations by client size without deriving IDs from names."""
        value = f"visible-client:{getattr(info,'width','')}x{getattr(info,'height','')}"
        return hashlib.sha256(value.encode('utf-8', errors='replace')).hexdigest()[:20]

    @staticmethod
    def safe_window_metadata(info):
        return {'left': int(info.left), 'top': int(info.top),
                'width': int(info.width), 'height': int(info.height),
                'capture_space': 'visible_desktop_physical_pixels'}

    def _accept_capture_for_context(self, info_context, geometry_context, generation, value, callback):
        if (self.info is info_context and self.geometry is geometry_context
                and getattr(self, '_screen_generation', generation) == generation):
            callback(value)

    def __init__(self, tk_root, root: Path, registry: Path | None = None,
                 data_root: Path | None = None):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root, self.project_root = tk_root, root.resolve()
        self.registry = registry or root / 'configs/candidates.json'
        self.data_root = data_root or root / 'data/live_sessions'
        self.profile_root = root / 'data/live_profiles/default'
        self.profile_root.mkdir(parents=True, exist_ok=True)
        self._screen_generation = 0
        self.bank = PieceTemplateBank(self.profile_root / 'pieces')
        self.detector = ReadyDetector()
        self.viewer_detector = ViewerDetector()
        self.orientation_detector = BoardOrientationDetector()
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
        self._viewer_wait_until = 0
        self.initial_verified = False
        self.monitoring = False
        self._window_items = []
        self._jobs = set()
        self._results = queue.Queue()
        self._generation = 0
        self._action_generation = 0
        self._cancel = threading.Event()
        self._closing = False
        self._calibration = None
        self._selected_square = None
        self._image_transform = (1.0, 0, 0)
        self._last_labels = None
        self._stable_count = 0
        self._legal_cache = None
        self._start_attempted = False
        self._ever_platform_started = False
        self._ack_deadline = None
        self._auto_hint_after = 0
        self._history_display = None
        self._initial_check_pending = False
        self._finish_pending = False
        self._precomputer = ReplyPrecomputer()
        self._precompute_context = None
        self._observation_signature = None
        self._observation_candidate = None
        self._last_diagnostic_at = 0.0
        self.root.title('揭棋实战评测助手')
        self.root.geometry('1200x860')
        self.root.minsize(980, 720)
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)
        self.root.bind('<Escape>', lambda _e: self._pause())
        self.root.bind('<F8>', lambda _e: self._pause())
        self._build()
        self._load_profile()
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
        self.canvas.create_text(270,200,text='选择窗口 → 开始辅助\n自动定位棋盘，无需先采样模板',fill='white',font=('Microsoft YaHei UI',14),justify='center')
        self.screen_var = tk.StringVar(value='尚未截屏')
        ttk.Label(left,textvariable=self.screen_var,wraplength=570).pack(fill='x',pady=5)
        tabs = ttk.Notebook(right); tabs.pack(fill='both',expand=True)
        play_shell=ttk.Frame(tabs)
        play_canvas=tk.Canvas(play_shell,highlightthickness=0,borderwidth=0)
        play_scroll=ttk.Scrollbar(play_shell,orient='vertical',command=play_canvas.yview)
        play_canvas.configure(yscrollcommand=play_scroll.set)
        play_scroll.pack(side='right',fill='y');play_canvas.pack(side='left',fill='both',expand=True)
        play=ttk.Frame(play_canvas,padding=10)
        play_window=play_canvas.create_window((0,0),window=play,anchor='nw')
        play.bind('<Configure>',lambda _e:play_canvas.configure(scrollregion=play_canvas.bbox('all')))
        play_canvas.bind('<Configure>',lambda event:play_canvas.itemconfigure(play_window,width=event.width))
        play_canvas.bind_all('<MouseWheel>',lambda event:play_canvas.yview_scroll(-1 if event.delta>0 else 1,'units'))
        calibration=ttk.Frame(tabs,padding=10); history=ttk.Frame(tabs,padding=10)
        tabs.add(play_shell,text='辅助'); tabs.add(calibration,text='高级：识别与窗口'); tabs.add(history,text='高级：修复与导出')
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
        ttk.Label(play,text='连续监测默认开启。人工提示模式下，你在平台走棋即可，助手自动记录。',wraplength=390,foreground='#677587').pack(fill='x',pady=8)
        self.diagnostic_trace_var=tk.BooleanVar(value=False)
        ttk.Checkbutton(history,text='测试过程采样（每秒局面快照）',variable=self.diagnostic_trace_var).pack(anchor='w')
        movebox=ttk.LabelFrame(history,text='补录实际走法 / 公开揭子：R车 N马 B象 A士 C炮 P兵',padding=8); movebox.pack(fill='x',pady=8)
        self.move_var=tk.StringVar();self.reveal_var=tk.StringVar();self.captured_var=tk.StringVar()
        for i,(label,var,example) in enumerate((('走法',self.move_var,'例如 a3a4'),('揭子',self.reveal_var,'暗子移动后必填'),('暗吃身份',self.captured_var,'确实看到才填，否则留空'))):
            ttk.Label(movebox,text=label).grid(row=i,column=0,sticky='w')
            ttk.Entry(movebox,textvariable=var,width=10).grid(row=i,column=1,padx=4,pady=3)
            ttk.Label(movebox,text=example,foreground='#677587').grid(row=i,column=2,sticky='w')
        ttk.Button(movebox,text='确认已观察到的走法',command=self._confirm_manual).grid(row=3,column=0,columnspan=3,sticky='ew',pady=5)
        resultrow=ttk.Frame(play);resultrow.pack(fill='x',pady=8)
        self.outcome_var=tk.StringVar(value='未知')
        ttk.Combobox(resultrow,textvariable=self.outcome_var,values=('未知','胜','和','负'),state='readonly',width=6).pack(side='left')
        ttk.Button(resultrow,text='记录赛果并结束',command=self._finish).pack(side='left',padx=5)
        ttk.Label(play,text='赛果由你核对终局页面；未知不会计作和棋。\nF8 / Esc 在助手有焦点时暂停；也可点顶部暂停。',foreground='#677587',wraplength=390).pack(fill='x')
        self.service_var=tk.StringVar(value='本地服务：正在检查 PaddleOCR / Qwen3-VL')
        ttk.Label(play,textvariable=self.service_var,wraplength=390,foreground='#566476').pack(fill='x',pady=8)
        ttk.Button(calibration,text='重新截屏与识别',command=self.capture).pack(fill='x',pady=3)
        ttk.Button(calibration,text='人工确认当前开局（备用）',command=self._verify_initial).pack(fill='x',pady=3)
        ttk.Button(calibration,text='点击平台准备页开始（一次）',command=self._start_platform).pack(fill='x',pady=3)
        ttk.Button(calibration,text='启动 / 检查本地视觉服务',command=self._check_local_services).pack(fill='x',pady=3)
        self.red_bottom=tk.BooleanVar(value=True)
        ttk.Checkbutton(calibration,text='红方在下（取消为黑方在下）',variable=self.red_bottom,command=self._change_orientation).pack(anchor='w')
        ttk.Button(calibration,text='在左图点棋盘左上、右下交点',command=self._begin_calibrate).pack(fill='x',pady=6)
        self.geometry_var=tk.StringVar(value='未标定；自动操作不可用')
        ttk.Label(calibration,textvariable=self.geometry_var,wraplength=390).pack(fill='x',pady=4)
        windowbox=ttk.LabelFrame(calibration,text='固定小程序客户区（物理像素）',padding=8);windowbox.pack(fill='x',pady=10)
        self.window_vars={}
        for i,(key,label) in enumerate((('left','左'),('top','上'),('width','宽'),('height','高'))):
            ttk.Label(windowbox,text=label).grid(row=i//2,column=(i%2)*2,sticky='e')
            var=tk.StringVar();self.window_vars[key]=var
            ttk.Entry(windowbox,textvariable=var,width=9).grid(row=i//2,column=(i%2)*2+1,padx=4,pady=3)
        ttk.Button(windowbox,text='固定到以上位置与尺寸',command=self._place).grid(row=2,column=0,columnspan=4,sticky='ew',pady=5)
        ttk.Label(calibration,text='备用模板采样：在左图选一格，再采样。\n标签 . 为空格，X/x 为红/黑暗子，明子用上述字母。\n日常辅助使用自动格点、OCR 与本地视觉。',wraplength=390).pack(fill='x',pady=8)
        self.square_var=tk.StringVar(value='尚未选中棋盘格')
        ttk.Label(calibration,textvariable=self.square_var).pack(fill='x')
        ttk.Button(calibration,text='采样选中格的棋子 / 空格',command=self._sample).pack(fill='x',pady=6)
        ttk.Button(calibration,text='导入准备页 / 实盘截图（离线标定）',command=self._open_image).pack(fill='x',pady=6)
        ttk.Label(calibration,text='当前规则：skyrule_Jieqi。其他平台须核对规则一致。视觉配置：configs/vision.json。',foreground='#8d5526',wraplength=390).pack(fill='x',pady=8)
        ttk.Label(history,text='授权历史（坐标 + 已观察身份后缀）\n纠正会留存原记录，并暂停全部自动操作。',wraplength=390).pack(fill='x')
        self.history_text=tk.Text(history,height=11,width=43,wrap='word');self.history_text.pack(fill='both',expand=True,pady=8)
        ttk.Button(history,text='按文本纠正授权历史',command=self._correct).pack(fill='x',pady=4)
        ttk.Button(history,text='恢复中断会话（保持暂停）',command=self._restore).pack(fill='x',pady=4)
        ttk.Button(history,text='汇总全部会话并导出 CSV',command=self._export).pack(fill='x',pady=4)
        self.record_var=tk.StringVar(value='记录位置：'+str(self.data_root))
        ttk.Label(history,textvariable=self.record_var,wraplength=390,foreground='#566476').pack(fill='x',pady=8)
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
        position_bound=name in {'hint','legal','confirm','correct','initial_check','execute','recognize','assist_sync',
                               'snapshot_sync','analysis','analysis_transition'}
        screen_bound=position_bound or name in {'capture','start','restore','platform_start'}
        def is_current():
            if generation!=self._generation:return False
            if screen_bound and (action_generation!=getattr(self,'_action_generation',0)
                    or screen_generation!=self._screen_generation
                    or info is not self.info or geometry is not self.geometry):return False
            if position_bound and controller is not self.controller:return False
            if position_bound and controller is None and name not in {'initial_check','recognize','snapshot_sync','analysis','analysis_transition'}:return False
            if position_bound and controller is not None and controller.position.position_hash!=position_hash:return False
            return True
        def execute():
            try:
                value=work()
                if self._closing:
                    if name in ('start','restore'):dispose_async_session(value)
                    return
                self._results.put((name,generation,done,value,None,kind,is_current))
            except Exception as error:
                if not self._closing:self._results.put((name,generation,done,None,error,kind,is_current))
        threading.Thread(target=execute,daemon=name not in ('start','restore'),name='live-'+name).start()

    def _drain(self):
        if self._closing:return
        try:self._drain_precompute()
        except Exception as error:self._error(error,'storage')
        while True:
            try:name,generation,done,value,error,kind,is_current=self._results.get_nowait()
            except queue.Empty:break
            self._jobs.discard(name)
            if name=='initial_check':self._initial_check_pending=False
            if name=='finish':self._finish_pending=False
            if not is_current():
                if name in ('start','restore') and value is not None:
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
        if self._jobs.intersection({'start','restore','capture','initial_check','execute','confirm','platform_start'}):
            self.status_var.set('屏幕操作正在进行，请稍后再更换窗口。');return
        index=self.target_combo.current()
        if index<0:return
        self._screen_generation += 1
        self.info=windows.get_window(self._window_items[index].hwnd)
        profile_root = self.project_root / 'data/live_profiles' / self.profile_identity(self.info)
        if profile_root != self.profile_root:
            self.profile_root = profile_root
            self.bank = PieceTemplateBank(self.profile_root / 'pieces')
            self.viewer_detector = ViewerDetector()
            self.geometry = self.labels = self.confidence = None
            self._profile_dimensions = None
            self._load_profile()
        self._set_window_fields();self.capture()

    def _set_window_fields(self):
        if self.info:
            for key,var in self.window_vars.items():var.set(str(getattr(self.info,key)))

    def capture(self):
        if hasattr(self,'recognizer'):
            return self._capture_assistance()
        if self.info is None:self.status_var.set('请先选择窗口。');return
        expected=self.info;geometry=self.geometry;generation=self._screen_generation
        def work():
            current=windows.get_window(expected.hwnd)
            if (current.left,current.top,current.width,current.height)!=(expected.left,expected.top,expected.width,expected.height):
                raise RuntimeError('小程序位置或尺寸已改变，请重新固定与标定')
            frame=windows.capture_window(expected.hwnd)
            ready=self.detector.detect(frame)
            observed=self.bank.observe(frame,geometry) if geometry else None
            return frame,ready,observed
        def done(value):
            self._accept_capture_for_context(expected, geometry, generation, value, self._captured)
        self._launch('capture',work,done,'recognition')

    def _captured(self,value):
        self.image,ready,observed=value
        self._image_live=True;self._image_time=time.monotonic()
        if self._profile_dimensions and tuple(self.image.size)!=tuple(self._profile_dimensions):
            self.geometry=None;observed=None
            self.viewer_detector=ViewerDetector()
            self._profile_dimensions=None
            self.geometry_var.set('窗口尺寸已改变，必须重新标定棋盘')
            if self.controller:self._pause()
            if self.recorder:
                try:self.recorder.append('calibration_invalidated',{'reason':'client_size_changed','actual_size':list(self.image.size)})
                except Exception:pass
        if observed:self.labels,self.confidence=observed
        else:self.labels,self.confidence=None,None
        if (self._session_is_active() and self.controller is None
                and ready>=.90 and not self._cancel.is_set()):
            self._viewer_wait_until=time.monotonic()+30
        if (self._session_is_active() and self.controller is None and ready < .90
                and not self._cancel.is_set() and not self._initial_check_pending):
            side=self.viewer_detector.detect(self.image)
            if side.viewer in {'w','b'} and .90<=side.confidence<=1.0:
                self._apply_viewer_detection(side,self.image)
            elif time.monotonic()>=getattr(self,'_viewer_wait_until',0):
                self._apply_viewer_detection(side,self.image)
            else:
                self.status_var.set('等待平台进入棋局并显示双方阵营边框；尚未启用建议与点击。')
        unknown=sum(p=='?' for p in self.labels) if self.labels else 90
        template_count=len(getattr(self.bank,'labels',()))
        self.screen_var.set(f'准备页匹配 {ready:.3f}　未知格 {unknown}/90　模板 {template_count}/17 类；图像来自可见桌面。')
        signature=(''.join(self.labels) if self.labels else None,ready>=0.92)
        if (self.recorder and self.controller and self.controller.phase!='finished'
                and signature!=self._observation_signature and 'observation' not in self._jobs):
            recorder,controller,geometry=self.recorder,self.controller,self.geometry
            frame=self.image.copy(); labels_snapshot=tuple(self.labels) if self.labels else None
            confidence_snapshot=tuple(self.confidence) if self.confidence else None
            position_hash=controller.position.position_hash
            self._observation_candidate=signature
            def persist_observation():
                evidence=self._save_evidence('observation',frame,geometry=geometry)
                recorder.append('observation',{'source':'visible_desktop',
                    'position_hash':position_hash,
                    'board_labels':''.join(labels_snapshot) if labels_snapshot else None,
                    'confidence':list(confidence_snapshot) if confidence_snapshot else None,
                    'unknown_squares':sum(p=='?' for p in labels_snapshot) if labels_snapshot else 90,
                    'ready_score':ready,'evidence':evidence})
            def observation_done(_value):
                self._observation_signature=self._observation_candidate
                self._observation_candidate=None
            self._launch('observation',persist_observation,observation_done,'storage')
        trace_toggle=getattr(self,'diagnostic_trace_var',None)
        now=time.monotonic()
        if (self.recorder and self.controller and self.controller.phase!='finished'
                and trace_toggle and trace_toggle.get()
                and now-getattr(self,'_last_diagnostic_at',0)>=1.0
                and 'diagnostic_trace' not in self._jobs):
            self._last_diagnostic_at=now
            recorder,controller,frame,geometry=self.recorder,self.controller,self.image.copy(),self.geometry
            position=controller.position;suggestion=controller.suggestion
            labels_snapshot=tuple(self.labels) if self.labels else None
            confidence_snapshot=tuple(self.confidence) if self.confidence else None
            def persist_trace():
                evidence=self._save_evidence('trace',frame,geometry=geometry)
                recorder.append('diagnostic_trace',{'source':'visible_desktop','viewer':position.viewer,
                    'side_to_move':position.side_to_move,'controller_phase':controller.phase,
                    'position_hash':position.position_hash,'history_length':len(position.history),
                    'recommended_move':suggestion.move if suggestion else None,
                    'recognized_board':''.join(labels_snapshot) if labels_snapshot else None,
                    'confidence':list(confidence_snapshot) if confidence_snapshot else None,
                    'geometry':geometry.to_dict() if geometry else None,'evidence':evidence})
            self._launch('diagnostic_trace',persist_trace,lambda _value:None,'storage')
        self._render()
        if ready>=0.92 and not self.initial_verified:self.status_var.set('已看到本场说明，可以标定窗口并启动本局记录。')
        if self.controller and self.initial_verified and ready<.90 and unknown:
            if not getattr(self.bank,'labels',None):
                self.status_var.set('当前窗口尺寸没有棋子模板，自动监测无法识别走法。请在标定页采样，或手工补录实际走法。')
            else:
                self.status_var.set(f'棋盘有 {unknown}/90 格无法识别。请移开遮挡窗口并核对标定，等待清晰画面。')
        if self.controller and self.initial_verified and self.controller.phase not in ('paused','finished') and self.labels:
            current=tuple(self.labels)
            self._stable_count=self._stable_count+1 if current==self._last_labels else 1
            self._last_labels=current
            if self._stable_count>=2 and current!=self.controller.position.board and '?' not in current:
                self._try_observed_transition(current,self.confidence)
        self._sync()
        # Only a successfully delivered capture may trigger the automatic loop.
        # A timer can run while a newer capture is still queued or has failed.
        if (self.monitoring and self.controller and self.initial_verified and self.loop_var.get()
                and ready<.90 and self.controller.phase=='waiting_our_turn'
                and time.monotonic()>getattr(self,'_auto_hint_after',0)
                and tuple(self.labels or ())==self.controller.position.board
                and self.confidence and min(self.confidence)>=.90):
            self._auto_hint_after=time.monotonic()+1;self._request_hint()

    def _poll(self):
        if self._closing:return
        if self.monitoring and self.info is not None:self.capture()
        if self.controller and self.controller.phase=='awaiting_confirmation' and self._ack_deadline and time.monotonic()>self._ack_deadline:
            self._ack_deadline=None;self._error(RuntimeError('点击后未确认到落子；请观察平台并手工确认，禁止盲目重试'),'execution')
        self.root.after(700,self._poll)

    def _toggle_loop(self):
        if not self.loop_var.get():return
        if not self._session_is_active():
            self.loop_var.set(False);self.status_var.set('请先启动本局记录。');return
        if not self.controller or not self.initial_verified:
            self.loop_var.set(False)
            if self.controller is None:self._resume()
            self.status_var.set('请先确认阵营并同步当前棋盘；已走棋时可补录实际走法，再开启连续监测。')
            return
        self._resume()
        if not self.monitoring:self.loop_var.set(False)

    def _load_profile(self):
        path=self.profile_root/'profile.json'
        try:
            if path.exists():
                data=json.loads(path.read_text(encoding='utf-8'))
                if data.get('profile_identity') != self.profile_identity(self.info) if self.info else data.get('profile_identity') is not None:
                    raise ValueError('window profile identity mismatch')
                self.geometry=BoardGeometry.from_dict(data['geometry']);self.red_bottom.set(self.geometry.red_bottom)
                self.viewer_detector=ViewerDetector(data.get('viewer_markers',()))
                self.geometry_var.set('已载入标定；截屏后核对格点，尺寸改变需重标定。')
                self._profile_dimensions=tuple(data['dimensions'])
            else:self._profile_dimensions=None
        except Exception:
            self.geometry=None;self._profile_dimensions=None;self.viewer_detector=ViewerDetector()

    def _save_profile(self):
        if self.geometry and self.image:
            payload={'profile_identity': self.profile_identity(self.info) if self.info else None,
                     'geometry':self.geometry.to_dict(),'dimensions':list(self.image.size),
                     'viewer_markers':list(getattr(self.viewer_detector,'markers',()))}
            self.profile_root.mkdir(parents=True,exist_ok=True)
            (self.profile_root/'profile.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
            self._profile_dimensions=self.image.size

    def _begin_calibrate(self):
        if self.image is None:self.status_var.set('请先截屏。');return
        if self.controller and self.controller.phase!='finished':self._pause()
        self._calibration=[];self.status_var.set('依次点击棋盘左上和右下交点（不是棋盘外框）。')

    def _canvas_click(self,event):
        if self.image is None:return
        scale,ox,oy=self._image_transform;x,y=(event.x-ox)/scale,(event.y-oy)/scale
        if not (0<=x<self.image.width and 0<=y<self.image.height):return
        if self._calibration is not None:
            self._calibration.append((x,y))
            if len(self._calibration)==2:
                try:
                    (left,top),(right,bottom)=self._calibration
                    self._screen_generation += 1
                    self.geometry=BoardGeometry(left,top,right,bottom,self.red_bottom.get())
                    self._save_profile();self.geometry_var.set(str(self.geometry.to_dict()))
                    self.status_var.set('棋盘已标定；请核对 90 个交点，再开始实战。')
                except Exception as error:self._error(error,'calibration')
                self._calibration=None;self._render()
        elif self.geometry:
            self._selected_square=self.geometry.square_at(x,y)
            self.square_var.set('选中：'+str(self._selected_square))
            self._render()

    def _change_orientation(self):
        if self.geometry:
            self._screen_generation += 1
            self._pause();self.geometry=replace(self.geometry,red_bottom=self.red_bottom.get())
            self._save_profile();self._render()

    def _place(self):
        if self.info is None:self.status_var.set('请先选择窗口。');return
        try:
            self._pause()
            before=self.info
            values={k:int(v.get()) for k,v in self.window_vars.items()}
            self.info=windows.place_window(self.info.hwnd,**values)
            if (before.width,before.height)!=(self.info.width,self.info.height):self.geometry=None
            self._set_window_fields();self.capture()
            self.status_var.set('窗口已固定。对局中发生移动会暂停；必要时重新标定。')
        except Exception as error:self._error(error,'window')

    def _sample(self):
        from tkinter import simpledialog
        if not self.geometry or self.image is None or not self._selected_square:
            self.status_var.set('请先标定并在图中选中一格。');return
        self._pause()
        value=simpledialog.askstring('采样棋子','输入屏幕上实际显示的标签：. X x R N B A K C P 或小写黑子',parent=self.root)
        if value is None:return
        try:
            self.bank.add(value.strip(),self.bank.crop_square(self.image,self.geometry,self._selected_square))
            self.status_var.set('模板已保存。空格和同类棋子可采多份，低置信度会保持未知。')
        except Exception as error:self._error(error,'calibration')

    def _open_image(self):
        from tkinter import filedialog
        from PIL import Image
        if self.controller and self.controller.phase!='finished':self._pause()
        path=filedialog.askopenfilename(filetypes=[('截图','*.png *.jpg *.jpeg *.bmp')])
        if path:
            try:
                self._screen_generation+=1
                self.image=Image.open(path).convert('RGB');self.labels=None
                self._image_live=False;self._image_time=None
                self._render();self.screen_var.set(f'离线图片 {self.image.size}；仅用于标定，不自动记作平台证据。')
            except Exception as error:self._error(error,'image')

    def _start(self):
        if 'start' in self._jobs or 'restore' in self._jobs:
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
        self._generation+=1;self._cancel=threading.Event();self.initial_verified=False
        self._start_attempted=False;self._ack_deadline=None;self._legal_cache=None
        self._observation_signature=None
        self._recognition_failure_frames=0;self._assist_notice='正在读取当前平台画面'
        self._snapshot=None;self._analysis_results={};self._analysis_legal={};self._snapshot_auto_blocked=False
        self.status_var.set('正在截取当前窗口、核对模型并启动辅助。')
        generation=self._generation;action_generation=getattr(self,'_action_generation',0)
        def preview(frame):
            self.image=frame;self._image_live=True;self._image_time=time.monotonic()
            self.screen_var.set('已截取当前窗口，正在加载引擎并准备识别…');self._render()
        def work():
            # Calibration and reading the UI can take longer than a cached
            # screenshot stays fresh. Validate the visible window at start.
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
                self.status_var.set('准备期间窗口或标定已改变，本次会话未激活，请重试。');return
            self.adapter,self.recorder,mode,viewer,candidate_id,current,frame=value
            self._session_mode,self._session_candidate_id=mode,candidate_id
            self._session_viewer=viewer
            self.viewer_var.set('auto')
            self.controller=None
            self._set_session_controls(True)
            self.monitoring=True
            if hasattr(self,'loop_var'):self.loop_var.set(True)
            if hasattr(self,'recognizer'):
                self.controller=None;self.geometry=None;self._screen_generation+=1
                self.info=current;self.image=frame;self._image_live=True;self._image_time=time.monotonic()
                self._observation=None;self._last_labels=None;self._stable_count=0
                self._set_window_fields();self._render()
            self._viewer_wait_until=time.monotonic()+30
            self.record_var.set(str(self.recorder.directory))
            self.status_var.set('辅助已开启：正在自动定位棋盘并同步；阵营不明确时确认一次红黑即可。')
            self._sync()
            if hasattr(self,'recognizer'):self.capture()
        self._launch('start',work,done,'model')

    def _verify_initial(self):
        from tkinter import messagebox
        if getattr(self,'initial_verified',False):
            self.status_var.set('本局初始局面已确认；不能用初局确认重置当前历史。')
            return
        if not self.controller and not self._session_is_active():self.status_var.set('请先启动本局记录。');return
        if self.controller and self.controller.phase=='finished':self.status_var.set('本局已结束，请启动新的记录。');return
        if self.controller and self.controller.position.history:self.status_var.set('已有历史，请使用实际走法确认或历史校正。');return
        if self._initial_check_pending or 'initial_check' in self._jobs:
            self.status_var.set('正在检查最新平台画面，请稍候。');return
        if self.info is None:self.status_var.set('请先选择平台窗口。');return
        expected=self.info;geometry=self.geometry;bank=self.bank;detector=self.detector
        viewer_detector=getattr(self,'viewer_detector',ViewerDetector());controller_snapshot=self.controller
        orientation_detector=getattr(self,'orientation_detector',BoardOrientationDetector())
        adapter=getattr(self,'adapter',None)
        selected_viewer=self.viewer_var.get() if hasattr(self,'viewer_var') else 'auto'
        action_generation=getattr(self,'_action_generation',0)
        position_hash=controller_snapshot.position.position_hash if controller_snapshot else None
        recorder=self.recorder
        self._initial_check_pending=True
        self.status_var.set('正在检查最新平台画面；不会把离线截图当成证据。')
        def work():
            current=windows.get_window(expected.hwnd)
            if (current.left,current.top,current.width,current.height)!=(expected.left,expected.top,expected.width,expected.height):
                raise RuntimeError('平台窗口已移动或改变尺寸，请重新固定和标定')
            frame=windows.capture_window(expected.hwnd)
            ready=detector.detect(frame)
            orientation=orientation_detector.detect(frame,geometry) if geometry else None
            board_geometry=(replace(geometry,red_bottom=orientation.red_bottom)
                            if orientation is not None and orientation.red_bottom is not None else geometry)
            observed=bank.observe(frame,board_geometry) if board_geometry else None
            side=viewer_detector.detect(frame)
            opening=None;opening_legal=None
            viewer=(controller_snapshot.position.viewer if controller_snapshot else
                    side.viewer if side.viewer in {'w','b'} and side.confidence>=.90 else selected_viewer)
            if (viewer in {'w','b'} and observed and observed[0] and '?' not in observed[0]
                    and min(observed[1])>=.90 and not is_initial_board(observed[0])):
                initial=ObservedPosition.initial(viewer)
                opening_legal=adapter.legal_moves(initial)
                opening=infer_transition(initial,observed[0],opening_legal,observed[1])
            return frame,ready,observed,side,orientation,board_geometry,opening,opening_legal
        def failed(error):
            self._initial_check_pending=False
            self._error(error,'recognition')
        def done(value):
            self._initial_check_pending=False
            if self.info is not expected or self.geometry is not geometry or controller_snapshot is not self.controller:return
            if controller_snapshot is None and self.viewer_var.get()!=selected_viewer:
                self.status_var.set('阵营选择已改变，请按新选择重新同步棋盘。');return
            frame,ready,observed,side,orientation,board_geometry,opening,opening_legal=value
            if ready>=0.90:raise RuntimeError('准备页仍在；请先进入对局后重新确认')
            self.image=frame;self._image_live=True;self._image_time=time.monotonic()
            self.labels,self.confidence=observed if observed else (None,None)
            board_known=bool(observed and observed[0] and '?' not in observed[0] and min(observed[1])>=.90)
            if board_known and not is_initial_board(observed[0]) and opening is None:
                raise RuntimeError('当前棋盘不能唯一还原为完整初局或对手首步；请先确认阵营并补录实际历史。')
            detected=side.viewer in {'w','b'} and .90<=side.confidence<=1.0
            if not detected and controller_snapshot is None:
                selected=self.viewer_var.get()
                if selected not in {'w','b'}:
                    self._apply_viewer_detection(side,frame)
                    return
                viewer=selected
                viewer_source='manual'
            else:
                viewer_source='platform'
            if geometry is not None and (orientation is None or orientation.red_bottom is None
                    or orientation.confidence < .90):
                self._pause()
                self.status_var.set('无法可靠核对棋盘朝向，已暂停。请重新标定或等待帅/将字形清晰后再确认。')
                return
            if controller_snapshot:
                viewer=controller_snapshot.position.viewer
                if detected and side.viewer!=viewer:
                    raise RuntimeError('平台阵营标记与本局已冻结阵营不符；请先核对会话。')
            else:
                viewer=side.viewer if detected else viewer
                if self.viewer_var.get()!='auto' and self.viewer_var.get()!=viewer:
                    self._pause()
                    self.status_var.set('手工选择阵营与自动识别不一致；已暂停，请核对实屏后再启动本局记录。')
                    return
            def context_current():
                return (action_generation==getattr(self,'_action_generation',0)
                    and controller_snapshot is self.controller and recorder is self.recorder
                    and self.info is expected and self.geometry is geometry
                    and (controller_snapshot is not None or self.viewer_var.get()==selected_viewer)
                    and (controller_snapshot is None or (controller_snapshot.phase!='finished'
                         and controller_snapshot.position.position_hash==position_hash)))
            color='红方' if viewer=='w' else '黑方'
            if opening is not None:
                move,reveal=opening
                accepted=messagebox.askyesno('核对对手首步',
                    f'我方为{color}，当前屏幕可唯一对应红方首步 {move}，揭子 {reveal or "无"}。\n'
                    '请核对只发生了这一着；确认后记录首步并切换为我方回合。',parent=self.root)
            elif observed and not board_known:
                accepted=messagebox.askyesnocancel('核对开局进度',
                    f'我方为{color}，当前棋盘识别不完整。\n'
                    '“是”：确认双方尚未走棋，使用完整初局。\n'
                    '“否”：已经走棋，保留阵营并暂停，先补录实际走法。\n'
                    '“取消”：暂不确认。',parent=self.root)
            else:
                accepted=messagebox.askyesno('核对完整初局',
                    f'我方为{color}。请对照刚截取的实屏确认完整揭棋初局、模式规则和阵营正确。\n'
                    '若已走棋，请取消并先补录实际走法。',parent=self.root)
            if accepted is None:return
            if not context_current():return
            if not accepted and (not observed or board_known):return
            if orientation is not None and orientation.red_bottom is not None and board_geometry!=geometry:
                self.geometry=board_geometry;self._screen_generation+=1
                self.red_bottom.set(board_geometry.red_bottom)
                self.geometry_var.set('已按实屏帅/将字形核对棋盘朝向。')
                self._save_profile()
                self.recorder.append('orientation_identified',{'red_bottom':board_geometry.red_bottom,
                    'confidence':orientation.confidence,'evidence':orientation.evidence})
            evidence=self._save_evidence('initial',frame,geometry=board_geometry)
            if controller_snapshot is None:
                if detected:self._apply_viewer_detection(side,frame)
                else:self._confirm_viewer(viewer,source=viewer_source,confidence=1.0,
                                          evidence={'frame':evidence} if evidence else {})
            active_controller=self.controller
            if not accepted:
                self._pause()
                self.status_var.set('阵营已确认，当前棋局已有走法。请在走法框补录对手首步及揭子，或在历史页校正后恢复监测。')
                self._sync();return
            if opening is not None:
                active_controller.confirm_move(opening[0],legal_moves=opening_legal,revealed=opening[1],
                    evidence={'source':'vision','frame':evidence})
                self.initial_verified=True;active_controller.resume();self.monitoring=True
                self._cancel=threading.Event();self._legal_cache=None;self._last_labels=None;self._stable_count=0
                self.status_var.set('已从实屏同步对手首步 '+opening[0]+'，当前轮到我方，可请求建议。')
                self._sync();return
            payload={'source':'human','position':active_controller.position.to_dict(),
                'board_observation':list(observed[0]) if observed else None,
                'unknown_squares':sum(p=='?' for p in observed[0]) if observed else 90,
                'evidence':evidence}
            self.recorder.append('initial_confirmed',payload)
            self.initial_verified=True;active_controller.resume();self.monitoring=True
            self._cancel=threading.Event()
            self.status_var.set('初局已确认，可请求建议；对手如已走棋，请先补录。');self._sync()
        self._launch('initial_check',work,done,'recognition')

    def _select_viewer(self):
        viewer=self.viewer_var.get()
        if viewer not in {'w','b'} or not self._session_is_active():return
        if self._jobs.intersection({'start','restore','initial_check'}):
            self.status_var.set('正在准备或核对棋盘，请稍候再确认阵营。');return
        if self.controller is not None:return
        self._confirm_viewer(viewer,source='manual',confidence=1.0,evidence={})
        if hasattr(self,'recognizer'):
            self._last_labels=None;self._stable_count=0
            self._assist_notice='我方阵营已确认，正在同步当前棋盘；轮次未知时可选择当前红方走或黑方走'
            self.status_var.set(self._assist_notice);self.capture();return
        self.status_var.set('阵营已确认。请同步当前棋盘；如果对手已走首步，可在走法框补录后恢复监测。')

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
            self.status_var.set('未读到明确阵营标记，已暂停。请在“我方”选 w=红方 / b=黑方，再同步棋盘或补录首步。')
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
                            '请同步当前棋盘；对手已走棋时可补录首步。')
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

    def _start_platform(self):
        if self.controller and self.controller.phase=='finished':self.status_var.set('本局已结束，不能再点击平台开始。');return
        if not self._session_is_active():self.status_var.set('请先启动本局记录。');return
        mode=self.controller.mode if self.controller else self._session_mode
        if mode!='auto':self.status_var.set('人工模式请直接在平台点击开始。');return
        if self.initial_verified or (self.controller and self.controller.position.history):
            self.status_var.set('对局已经开始，不能再点击平台开始。');return
        if self._start_attempted:self.status_var.set('本局已尝试开始，不会重复点击。');return
        if 'platform_start' in self._jobs:self.status_var.set('正在处理本次开始请求。');return
        expected=self.info
        if expected is None:return
        if self._cancel.is_set():self.status_var.set('请先恢复会话，再开始平台对局。');return
        self._start_attempted=True
        recorder=self.recorder;cancel=self._cancel;generation=self._generation;controller=self.controller
        action_generation=getattr(self,'_action_generation',0)
        geometry=self.geometry
        def cancelled():
            return (cancel.is_set() or generation!=self._generation
                or action_generation!=getattr(self,'_action_generation',0)
                or recorder is not self.recorder or controller is not self.controller
                or expected is not self.info or geometry is not self.geometry
                or (controller is not None and controller.phase=='finished'))
        def work():
            if cancelled():raise EngineCancelled('Cancelled platform start')
            windows.focus_window(expected.hwnd)
            frame=windows.capture_window(expected.hwnd)
            point=self.detector.start_point(frame)
            if point is None:raise RuntimeError('未可靠定位准备页开始按钮，请由你在平台点击')
            recorder.append('platform_start_attempted',{'source':'user_explicit_button','window':self.safe_window_metadata(expected)})
            port=_ClickPort(expected);port.guard(*point)
            if cancelled():raise EngineCancelled('Cancelled platform start')
            port.click(*point)
            self._ever_platform_started=True
            return point
        self._launch('platform_start',work,lambda _p:self.status_var.set('开始已点击一次，等待平台进入初局。'),'execution')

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
            self.status_var.set('上一手操作尚未核对；请先确认实际走法或校正历史。');return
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
            self.move_var.set(suggestion.move)
            self.status_var.set('建议已就绪。请在平台走棋，助手会自动记录实际落子。' if hasattr(self,'recognizer')
                                else '建议已就绪。人工模式请在小程序点源格与目标格，再确认实际走法。')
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
        if not self.geometry or self.info is None:self.status_var.set('请先标定窗口与棋盘。');return
        controller=self.controller;expected=self.info;geometry=self.geometry;position=controller.position
        suggested_move=controller.suggestion.move
        self._cancel=threading.Event();cancel=self._cancel
        def work():
            if cancel.is_set() or controller is not self.controller or self.geometry is not geometry:
                raise EngineCancelled('Execution cancelled before focus')
            windows.focus_window(expected.hwnd)
            frame=windows.capture_window(expected.hwnd)
            if hasattr(self,'recognizer'):
                observed=self.recognizer.observe(frame,geometry=geometry,allow_vlm=False)
                current=windows.get_window(expected.hwnd)
                if (current.left,current.top,current.width,current.height)!=(expected.left,expected.top,expected.width,expected.height):
                    return False
                if not observed.complete or observed.geometry.red_bottom!=geometry.red_bottom:return False
                actual=observed.geometry
                if max(abs(getattr(actual,k)-getattr(geometry,k)) for k in ('left','top','right','bottom'))>2:return False
                labels,confidence=observed.board,observed.confidence
                if tuple(labels)!=position.board:return False
            else:labels,confidence=self.bank.observe(frame,geometry)
            threshold=BOARD_CONFIDENCE_THRESHOLD if hasattr(self,'recognizer') else .90
            if tuple(labels)!=position.board or any(c<threshold for c in confidence):
                raise RuntimeError('执行前无法完整确认屏幕等于当前局面；请完善模板或使用人工提示')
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

    def _confirm_manual(self):
        if 'confirm' in self._jobs or self._finish_pending:return
        if not self.controller or not self.adapter:
            self.status_var.set('请先开始记录并确认阵营；已走棋时可直接补录实际走法。');return
        before=self.controller.position
        move=self.move_var.get().strip()
        reveal=self.reveal_var.get().strip() or None;captured=self.captured_var.get().strip() or None
        if reveal:reveal=reveal.upper() if before.side_to_move=='w' else reveal.lower()
        if captured:captured=captured.lower() if before.side_to_move=='w' else captured.upper()
        try:before.apply(move,reveal,captured)
        except Exception as error:self.status_var.set(str(error));return
        self._confirm_transition(before,move,reveal,captured,'human')

    def _confirm_transition(self,before,move,reveal,captured,source):
        adapter=self.adapter;expected=self.info;controller=self.controller
        geometry=self.geometry;bank=self.bank if source=='vision' else None
        recorder=self.recorder;generation=self._generation
        observation=getattr(self,'_observation',None)
        verified=self._verified_analysis_frame(observation) if source=='vision' and hasattr(self,'recognizer') else None
        def work():
            if generation!=self._generation or controller is not self.controller or recorder is not self.recorder:
                raise EngineCancelled('Stale move confirmation')
            legal=adapter.legal_moves(before)
            frame=verified if verified is not None else (windows.capture_window(expected.hwnd) if expected else None)
            if source=='vision':
                if frame is None or geometry is None:
                    raise RuntimeError('屏幕确认需要当前窗口和棋盘标定')
                if hasattr(self,'recognizer'):
                    observed=observation if verified is not None else self.recognizer.observe(frame,geometry=geometry,allow_vlm=False)
                    current=windows.get_window(expected.hwnd)
                    if (current.left,current.top,current.width,current.height)!=(expected.left,expected.top,expected.width,expected.height):return None
                    if not observed.complete or observed.geometry.red_bottom!=geometry.red_bottom:return None
                    labels,confidence=observed.board,observed.confidence
                else:labels,confidence=bank.observe(frame,geometry)
                if infer_transition(before,labels,legal,confidence)!=(move,reveal):
                    if hasattr(self,'recognizer'):return None
                    raise RuntimeError('最新屏幕未确认该着法；已暂停，请核对实际棋盘和历史')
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
            self.move_var.set('');self.reveal_var.set('');self.captured_var.set('')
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
        elif hasattr(self,'recognizer'):
            self._begin_snapshot(self._observation)
        else:self._error(RuntimeError('稳定棋盘变化不能解释为一个合法着法；请校正实际历史'),'recognition')

    def _pause(self):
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
        self.status_var.set('已暂停。核对屏幕与历史后可恢复；不会自动重发点击。');self._sync()

    def _resume(self):
        if getattr(self,'_jobs',set()).intersection({'confirm','correct','initial_check','assist_sync'}):
            self.status_var.set('请等待实际走法、历史校正或开局同步完成后，再恢复监测。');return
        if self.controller is None and self._session_is_active():
            try:self.recorder.append('session_running',{'reason':'Waiting for viewer identification'})
            except Exception:
                self._error(RuntimeError('无法写入恢复监测事件'),'storage')
                return
            self._action_generation=getattr(self,'_action_generation',0)+1;self._cancel.set()
            self._cancel=threading.Event();self.monitoring=True;self.loop_var.set(hasattr(self,'recognizer'))
            self._viewer_wait_until=time.monotonic()+30
            self.status_var.set('正在读取当前棋盘；我方阵营未知时先显示双边建议。')
            self._sync()
            return
        if self.controller:
            if self.controller.requires_reconciliation:
                self.status_var.set('此局面存在未确认的点击尝试。先确认平台实际走法，或校正历史后再恢复。')
                return
            try:
                self.controller.resume()
                # Never clear a token still owned by cancelled background work.
                self._action_generation=getattr(self,'_action_generation',0)+1;self._cancel.set()
                self._cancel=threading.Event()
                if hasattr(self,'recognizer'):self.loop_var.set(True)
                self.monitoring=True;self._sync()
            except Exception as error:self._error(error)

    def _correct(self):
        if not self.controller or not self.adapter:self.status_var.set('请先开始或恢复会话。');return
        if 'correct' in self._jobs:return
        self._pause();tokens=self.history_text.get('1.0','end').split();position=self.controller.position;adapter=self.adapter
        def work():
            if len(tokens)>240:raise RuntimeError('揭棋实战记录超过 240 半回合上限，请先拆分或复核。')
            deadline=time.monotonic()+60
            check=position.base_position()
            for token in tokens:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise RuntimeError('历史校验超过 60 秒上限，请拆分并分段校验。')
                try:
                    legal=adapter.legal_moves(check,timeout_s=min(5.0,remaining))
                except EngineTerminalPosition as error:
                    raise RuntimeError('校正历史在规则终局后仍包含走法，请核对后重试') from error
                if token[:4] not in legal:
                    raise RuntimeError('校正历史包含非法走法：'+token)
                check=check.apply_token(token)
            return tokens
        def done(value):
            if self.controller.position.position_hash!=position.position_hash:return
            self.controller.correct_history(value,reason='User corrected observed history')
            self._legal_cache=None;self._last_labels=None;self.initial_verified=True
            self.status_var.set('已追加历史校正事件。请核对平台后手动恢复。');self._sync()
        self._launch('correct',work,done,'rules')

    def _restore(self):
        from tkinter import filedialog
        if 'restore' in self._jobs or 'start' in self._jobs:
            self.status_var.set('会话正在准备，请稍候。');return
        if self._session_is_active():self.status_var.set('请先结束当前会话。');return
        directory=filedialog.askdirectory(initialdir=str(self.data_root),title='选择包含 session.json 的会话目录')
        if not directory:return
        self._cancel_precompute('restore')
        expected=self.info
        if expected is None:self.status_var.set('请先选择要恢复的小程序窗口。');return
        self._generation+=1
        def work():
            recorder=SessionRecorder.resume(Path(directory))
            adapter=None
            try:
                metadata=recorder.metadata;candidate_id=metadata['candidate'].get('candidate_id',metadata['candidate'].get('id'))
                spec=next(s for s in self.specs if s.id==candidate_id)
                if spec.fingerprint().get('fingerprint')!=metadata['candidate'].get('fingerprint'):
                    raise RuntimeError('恢复时模型指纹与原会话不一致')
                viewer=metadata.get('viewer','unknown')
                if viewer not in {'w','b'}:
                    viewer=next((event['payload']['viewer'] for event in recorder.events
                                 if event['type']=='viewer_identified'),'unknown')
                from .snapshot import restore_analysis_state
                position,pending,mode=restore_analysis_state(recorder.events,viewer,metadata['mode'])
                adapter=EngineAdapter(spec,self.project_root)
                return adapter,recorder,position,spec.id,mode,viewer,pending
            except Exception:
                if adapter:adapter.close()
                recorder.close();raise
        def done(value):
            self.adapter,self.recorder,position,candidate_id,mode,viewer,pending=value
            self._snapshot=pending;self._analysis_results={};self._analysis_legal={}
            self._snapshot_auto_blocked=bool(pending or (position and position.base_fen)
                or any(event['type']=='analysis_started' for event in self.recorder.events))
            self._session_mode,self._session_candidate_id,self._session_viewer=mode,candidate_id,viewer
            self.controller=LiveController(position,candidate_id,mode,self.recorder) if position else None
            self.candidate_combo.current(next(i for i,spec in enumerate(self.specs) if spec.id==candidate_id))
            self.mode_var.set(mode);self.viewer_var.set(viewer if viewer in {'w','b'} else 'auto')
            self._set_session_controls(True)
            if self.controller:
                self.controller.restore_attempts(self.recorder.events)
                self.controller.pause('Restored; verify platform before resume')
            self.initial_verified=bool(pending or (self.controller and any(event['type'] in {
                'initial_confirmed','move_executed','correction','analysis_resolved'} for event in self.recorder.events)))
            self._cancel.set();self.loop_var.set(False);self.monitoring=False
            self._legal_cache=None;self._start_attempted=True
            self.record_var.set(str(self.recorder.directory));self.status_var.set(
                '已恢复会话，但阵营尚未识别。进入完整初局后确认阵营。' if not self.controller
                else '会话已恢复并暂停。核对窗口、朝向与历史后再恢复。')
            self._sync()
        self._launch('restore',work,done,'storage')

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
                and not self._jobs.intersection({'execute','confirm','correct','hint'})):
            self.monitoring=False;self.loop_var.set(False);self._cancel.set();self._action_generation+=1
            self.status_var.set('正在停止识别并保存本局…')
            self.root.after(200,self._finish)
            return
        if self._finish_pending or self._jobs.intersection({'execute','confirm','platform_start','start','restore','initial_check','hint','correct','observation'}):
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
            if self._jobs.intersection({'execute','confirm','platform_start','hint','correct'}):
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
        def failed(error):
            self._finish_pending = False
            self._error(error, 'storage')
        self._launch('finish', work, done, 'storage')

    def _export(self):
        def work():
            summary=summarize_sessions(self.data_root)
            path=export_summary(self.data_root,self.data_root/'summary.csv')
            return summary,path
        def done(value):
            summary,path=value
            self.status_var.set(f"已导出完整记录 {summary['sessions']} 局、中途接入 {summary['analysis_sessions']} 局；{path}")
        self._launch('export',work,done,'storage')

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
        elif not self.initial_verified:self.hint_var.set('请同步当前棋盘；已走棋时可补录实际走法')
        elif self.controller.phase=='paused':self.hint_var.set('已暂停：'+self.controller.reason)
        elif getattr(self,'labels',None) and '?' in self.labels:
            self.hint_var.set(f'棋盘识别未完成（{self.labels.count("?")}/90 格未知）\n请核对模板、标定与窗口遮挡；也可手工补录走法')
        else:self.hint_var.set('等待我方建议' if p.viewer==p.side_to_move else '等待对手实际走法')
        if 'correct' not in self._jobs:
            history=' '.join(p.history)
            if self._history_display!=history:
                self.history_text.delete('1.0','end');self.history_text.insert('1.0',' '.join(p.history))
                self._history_display=history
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
        scale=min(w/self.image.width,h/self.image.height)
        width,height=max(1,int(self.image.width*scale)),max(1,int(self.image.height*scale))
        ox,oy=(w-width)//2,(h-height)//2
        self._image_transform=scale,ox,oy
        self._photo=ImageTk.PhotoImage(self.image.resize((width,height),Image.Resampling.LANCZOS))
        canvas.delete('all');canvas.create_image(ox,oy,image=self._photo,anchor='nw')
        if self.geometry:
            g=self.geometry
            for row in range(10):
                for col in range(9):
                    square=chr(97+col)+str(row);x,y=g.point(square)
                    px,py=ox+x*scale,oy+y*scale
                    color='#50d7e5' if square!=self._selected_square else '#fff04d'
                    canvas.create_oval(px-2,py-2,px+2,py+2,fill=color,outline='')
                    if col in (0,8):canvas.create_text(px,py-9,text=square,fill=color,font=('Arial',8,'bold'))
            self._render_hint_arrows(scale,ox,oy)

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
            if name in ('start','restore') and value is not None:dispose_async_session(value)
        self.root.destroy()


def run(root: Path, registry: Path | None = None, data_root: Path | None = None):
    windows.enable_dpi_awareness()
    import tkinter as tk
    window=tk.Tk()
    EvaluationApp(window,root,registry,data_root)
    window.mainloop()
