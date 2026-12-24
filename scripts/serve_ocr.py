"""PaddleOCR CPU service. Run with the isolated Paddle environment."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_evaluation.local_http import decode_image, serve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    import numpy as np
    import paddle
    import paddleocr
    from paddleocr import PaddleOCR
    from paddlex import create_model

    print('Loading PaddleOCR on CPU...', flush=True)
    pipeline = PaddleOCR(text_detection_model_name='PP-OCRv5_mobile_det',
        text_recognition_model_name='PP-OCRv5_mobile_rec',
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device='cpu', cpu_threads=3, enable_mkldnn=False)
    recognizer = create_model('PP-OCRv5_mobile_rec', device='cpu', enable_mkldnn=False)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, status=200):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            if self.path != '/health':return self.reply({'error':'not_found'},404)
            self.reply({'ready':True, 'service':'PaddleOCR', 'version':paddleocr.__version__, 'paddle_version':paddle.__version__,
                        'device':'cpu', 'model':'PP-OCRv5_mobile'})

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 24_000_000:raise ValueError('Request too large')
                body = json.loads(self.rfile.read(length)); started=time.monotonic()
                with lock:
                    if self.path == '/ocr':
                        image = decode_image(body['image'])
                        pages = list(pipeline.predict(np.asarray(image)[:,:,::-1]))
                        entries=[]
                        for page in pages:
                            result=page.json;result=result.get('res',result)
                            for text,score,box in zip(result['rec_texts'],result['rec_scores'],result['rec_polys']):
                                entries.append({'text':str(text),'confidence':float(score),
                                                'box':[[float(x),float(y)] for x,y in box]})
                        value={'entries':entries}
                    elif self.path == '/recognize':
                        patches=body['images']
                        if not isinstance(patches,list) or len(patches)>90:raise ValueError('Too many patches')
                        images=[np.asarray(decode_image(image))[:,:,::-1] for image in patches]
                        entries=[]
                        for result in recognizer.predict(images,batch_size=16):
                            data=result.json;data=data.get('res',data)
                            entries.append({'text':str(data['rec_text']),'confidence':float(data['rec_score'])})
                        value={'entries':entries}
                    else:return self.reply({'error':'not_found'},404)
                value['elapsed_ms']=round((time.monotonic()-started)*1000,1)
                self.reply(value)
            except Exception as error:
                print(type(error).__name__,str(error),flush=True)
                self.reply({'error':str(error)},400)

        def log_message(self, fmt, *args):
            print(self.log_date_time_string(),fmt % args,flush=True)

    serve(Handler,args.port)


if __name__ == '__main__':main()
