"""Launch the desktop assistant or run bounded offline diagnostics."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys


def main(argv=None):
    parser=argparse.ArgumentParser(description='揭棋辅助：选择窗口、开始辅助；自动识别与连续跟踪')
    parser.add_argument('--registry',type=Path,help='候选模型 JSON 注册表')
    parser.add_argument('--data-dir',type=Path,help='本地评测记录目录')
    parser.add_argument('--diagnose',action='store_true',help='离线检查依赖、候选与规则程序，不操作平台')
    parser.add_argument('--engine-smoke',action='store_true',help='运行一次真实引擎初局推荐，不操作平台')
    parser.add_argument('--summarize',action='store_true',help='汇总已保存的评测会话并导出 summary.csv')
    parser.add_argument('--audit-profile',type=Path,help='检查含 samples.json 的本地标定目录，不操作平台')
    parser.add_argument('--recognize-image',type=Path,help='通过本地 OCR / 视觉服务识别离线截图，不记录对局')
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[1]
    registry=args.registry or root/'configs/candidates.json'
    data_dir=args.data_dir or root/'data/live_sessions'
    if args.recognize_image:
        from PIL import Image
        from .recognition import LocalRecognizer
        observation=LocalRecognizer.from_file(root/'configs/vision.json').observe(Image.open(args.recognize_image).convert('RGB'))
        print(json.dumps({**observation.diagnostics(),'complete':observation.complete,
                          'board':''.join(observation.board)},ensure_ascii=False,indent=2))
        return 0 if observation.complete else 2
    if args.audit_profile:
        from .calibration import audit_profile
        report=audit_profile(args.audit_profile)
        output=args.audit_profile/'audit.json'
        output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(json.dumps(report,indent=2,ensure_ascii=False))
        return 0
    if args.diagnose or args.engine_smoke:
        dependencies={m:importlib.util.find_spec(m) is not None for m in ('tkinter','PIL','cv2','numpy','win32gui')}
        from .candidates import load_candidates
        candidates=load_candidates(registry,root)
        report={'python':sys.version.split()[0],'platform':sys.platform,'dependencies':dependencies,
                'candidates':[s.fingerprint() for s in candidates],
                'rules_oracle_present':(root/'runtime/rules_oracle.exe').is_file(),
                'platform_match_started':False}
        from .local_services import ensure_services
        report['local_vision_services']=ensure_services(root,start=False)
        if args.engine_smoke:
            from .engine_adapter import EngineAdapter
            from .observed_state import ObservedPosition
            with EngineAdapter(candidates[0],root) as adapter:
                suggestion=adapter.suggest(ObservedPosition.initial(),budget_ms=1500)
            report['engine_smoke']=suggestion.to_dict()
        print(json.dumps(report,indent=2,ensure_ascii=False))
        return 0
    if args.summarize:
        from .reporting import summarize_sessions,export_summary
        print(json.dumps(summarize_sessions(data_dir),indent=2,ensure_ascii=False))
        print(str(export_summary(data_dir,data_dir/'summary.csv')))
        return 0
    from .app import run
    run(root,registry,data_dir)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
