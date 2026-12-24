"""Local Qwen3-VL service exposing a bounded OpenAI-compatible image endpoint."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from live_evaluation.local_http import decode_image, serve


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():raise RuntimeError('This deployment requires a CUDA GPU')
    torch.set_num_threads(2)
    print('Loading Qwen3-VL on GPU...',flush=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(str(args.model_dir),
        dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True)
    processor=AutoProcessor.from_pretrained(str(args.model_dir),local_files_only=True)
    model.eval();lock=threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self,value,status=200):
            data=json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)

        def do_GET(self):
            if self.path=='/health':
                return self.reply({'ready':True,'service':'Qwen3-VL','model':args.model_dir.name,
                    'device':'cuda:0','gpu':torch.cuda.get_device_name(0)})
            if self.path=='/v1/models':return self.reply({'data':[{'id':args.model_dir.name,'object':'model'}]})
            self.reply({'error':'not_found'},404)

        def do_POST(self):
            if self.path!='/v1/chat/completions':return self.reply({'error':'not_found'},404)
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=24_000_000:raise ValueError('Invalid request size')
                body=json.loads(self.rfile.read(length));messages=[]
                if body.get('model',args.model_dir.name)!=args.model_dir.name:raise ValueError('Requested model is not loaded')
                for message in body['messages']:
                    content=message['content'];parts=[]
                    if isinstance(content,str):content=[{'type':'text','text':content}]
                    for part in content:
                        if part['type']=='text':parts.append({'type':'text','text':str(part['text'])[:12000]})
                        elif part['type']=='image_url':
                            image=decode_image(part['image_url']['url']);image.thumbnail((1100,1100))
                            parts.append({'type':'image','image':image})
                    messages.append({'role':message['role'],'content':parts})
                if not lock.acquire(blocking=False):return self.reply({'error':'busy'},429)
                try:
                    started=time.monotonic()
                    inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                        return_dict=True,return_tensors='pt').to('cuda:0')
                    with torch.inference_mode():
                        output=model.generate(**inputs,max_new_tokens=min(700,max(1,int(body.get('max_tokens',400)))),
                            do_sample=False,max_time=9.0)
                    generated=output[:,inputs['input_ids'].shape[1]:]
                    answer=processor.batch_decode(generated,skip_special_tokens=True)[0]
                    elapsed=round((time.monotonic()-started)*1000,1)
                finally:lock.release()
                self.reply({'model':args.model_dir.name,'choices':[{'message':{'role':'assistant','content':answer}}],
                    'elapsed_ms':elapsed,'usage':{'completion_tokens':generated.shape[1]}})
            except Exception as error:
                print(type(error).__name__,str(error),flush=True)
                self.reply({'error':str(error)},400)

        def log_message(self,fmt,*values):print(self.log_date_time_string(),fmt % values,flush=True)

    serve(Handler,args.port)


if __name__=='__main__':main()
