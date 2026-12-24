"""Small loopback-only JSON/image transport shared by the local services."""
from __future__ import annotations

import base64
import io
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from PIL import Image


def local_url(value: str) -> str:
    parsed = urlparse(value)
    if (parsed.scheme != 'http' or parsed.hostname not in {'localhost', '127.0.0.1', '::1'}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('本地视觉服务地址必须是 http://127.0.0.1:<端口>')
    return value.rstrip('/')


def encode_image(image: Image.Image) -> str:
    output = io.BytesIO()
    image.convert('RGB').save(output, format='PNG')
    return base64.b64encode(output.getvalue()).decode('ascii')


def decode_image(value: str) -> Image.Image:
    if not isinstance(value, str) or len(value) > 24_000_000:
        raise ValueError('Invalid image payload')
    if value.startswith('data:'):
        value = value.split(',', 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError('Image exceeds the local service limit')
        return image.convert('RGB')


def request_json(base: str, path: str, payload=None, *, timeout: float = 10):
    url = local_url(base) + path
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8') if payload is not None else None
    request = Request(url, data=data, headers={'Content-Type': 'application/json'})
    try:
        # A system HTTP proxy must never receive local screenshots.
        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self,*_args,**_kwargs):
                raise URLError('Local service redirects are disabled')
        with build_opener(ProxyHandler({}),NoRedirect()).open(request, timeout=timeout) as response:
            result=json.loads(response.read(4_000_001).decode('utf-8'))
            if not isinstance(result,dict):raise ValueError('Local service result must be a JSON object')
            return result
    except HTTPError as error:
        raise RuntimeError(f'本地服务返回 HTTP {error.code}') from error
    except (URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f'本地视觉服务不可用：{local_url(base)}') from error


def serve(handler, port: int):
    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(('127.0.0.1', port), handler)
    server.daemon_threads = True
    print(f'LOCAL_SERVICE_READY http://127.0.0.1:{port}', flush=True)
    server.serve_forever()
