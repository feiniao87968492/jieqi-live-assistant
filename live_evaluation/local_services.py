"""Start configured loopback services without opening console windows."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
import time

from .local_http import request_json

_lock=threading.Lock()


def ensure_services(root: Path, *, start=True):
    config_path=root/'configs/vision.json'
    config=json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    runtime_path=root/'configs/runtime.local.json'
    runtime=json.loads(runtime_path.read_text(encoding='utf-8')) if runtime_path.exists() else {}
    report={}
    with _lock:
        for name,url_key,port in [('ocr','ocr_url',8766),('vlm','vlm_url',8765)]:
            url=config.get(url_key,f'http://127.0.0.1:{port}')
            try:
                health=request_json(url,'/health',timeout=.5)
                if health.get('ready') and health.get('service')==('PaddleOCR' if name=='ocr' else 'Qwen3-VL'):
                    report[name]={'state':'ready',**health};continue
                report[name]={'state':'error','reason':'端口被其他服务占用'};continue
            except (RuntimeError,ValueError):pass
            entry=runtime.get(name)
            if not entry:
                report[name]={'state':'unconfigured','reason':'运行 scripts/setup_local_vision.ps1 配置本机服务'};continue
            if not start:
                report[name]={'state':'stopped'};continue
            python=Path(entry['python']);model=Path(entry.get('model_dir','.'))
            if not python.is_file() or (name=='vlm' and not (model/'model.safetensors').is_file()):
                report[name]={'state':'error','reason':'本机 Python 或模型路径缺失'};continue
            from urllib.parse import urlparse
            actual_port=urlparse(url).port or 80
            runtime_root=Path(runtime['runtime_root']);logs=runtime_root/'logs';logs.mkdir(parents=True,exist_ok=True)
            marker=logs/f'{name}.starting'
            if marker.exists() and time.time()-marker.stat().st_mtime<90:
                report[name]={'state':'loading','logs':str(logs)};continue
            marker.write_text(str(time.time()),encoding='utf-8')
            env=os.environ.copy();env.update({'HF_HOME':str(runtime_root/'huggingface'),
                'HF_HUB_DISABLE_XET':'1','PADDLE_PDX_CACHE_HOME':str(runtime_root/'paddle-cache'),
                'PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK':'True','PYTHONUTF8':'1'})
            command=[str(python),'-X','utf8','-u',str(root/'scripts'/f'serve_{name}.py'),'--port',str(actual_port)]
            if name=='vlm':command.extend(['--model-dir',str(model)])
            try:
                with (logs/f'{name}.out.log').open('ab') as out,(logs/f'{name}.err.log').open('ab') as err:
                    process=subprocess.Popen(command,cwd=str(root),env=env,stdout=out,stderr=err,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                (logs/f'{name}.pid').write_text(str(process.pid),encoding='ascii')
                report[name]={'state':'loading','pid':process.pid,'logs':str(logs)}
            except OSError as error:report[name]={'state':'error','reason':str(error)}
    return report


if __name__=='__main__':
    print(json.dumps(ensure_services(Path(__file__).resolve().parents[1]),ensure_ascii=False,indent=2))
