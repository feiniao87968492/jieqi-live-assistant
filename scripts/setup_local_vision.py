"""Install the two local backends and write machine-specific paths (not tracked)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import venv


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime-root',type=Path,default=Path('E:/chessmodel-runtime') if Path('E:/').exists() else Path(os.environ['LOCALAPPDATA'])/'chessmodel-runtime')
    parser.add_argument('--skip-install',action='store_true',help='Reuse already installed Python packages and model files')
    args=parser.parse_args();runtime=args.runtime_root.resolve();runtime.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    os.environ.update({'HF_HOME':str(runtime/'huggingface'),'HF_HUB_DISABLE_XET':'1','HF_HUB_DOWNLOAD_TIMEOUT':'60'})
    ocr_python=runtime/'ocr/Scripts/python.exe'
    if not ocr_python.exists():venv.create(runtime/'ocr',with_pip=True)
    if not args.skip_install:
        subprocess.run([str(ocr_python),'-m','pip','install','--disable-pip-version-check','--no-input',
            '--cache-dir',str(runtime/'pip-cache'),'paddlepaddle==3.3.1','paddleocr==3.7.0'],check=True)
        # Reuse a working local CUDA PyTorch install; otherwise install CUDA128.
        cuda=subprocess.run([sys.executable,'-c','import torch; assert torch.cuda.is_available()'],capture_output=True).returncode==0
        if not cuda:
            subprocess.run([sys.executable,'-m','pip','install','--cache-dir',str(runtime/'pip-cache'),
                'torch','torchvision','--index-url','https://download.pytorch.org/whl/cu128'],check=True)
        subprocess.run([sys.executable,'-m','pip','install','--cache-dir',str(runtime/'pip-cache'),
            'transformers>=5.3,<6','accelerate>=1.0','Pillow>=10'],check=True)
    subprocess.run([str(ocr_python),'-c','import paddle,paddleocr; print("PaddleOCR packages ready")'],check=True)
    model_dir=runtime/'models/Qwen3-VL-2B-Instruct'
    if not args.skip_install or not (model_dir/'model.safetensors').is_file():
        from huggingface_hub import snapshot_download
        snapshot_download('Qwen/Qwen3-VL-2B-Instruct',local_dir=str(model_dir),
            allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],max_workers=2)
    config={'runtime_root':str(runtime),'ocr':{'python':str(ocr_python)},
        'vlm':{'python':sys.executable,'model_dir':str(model_dir)}}
    (root/'configs/runtime.local.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    sys.path.insert(0,str(root))
    from live_evaluation.local_services import ensure_services
    print(json.dumps(ensure_services(root),ensure_ascii=False,indent=2))
    print('Runtime:',runtime)


if __name__=='__main__':main()
