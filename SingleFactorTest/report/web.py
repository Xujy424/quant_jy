"""单因子研究网页。python -m v2.SingleFactorTest.report.web --root Z:/ --port 8765"""
from __future__ import annotations
import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import ssl
import threading
import time
from urllib.parse import urlparse

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "v2.SingleFactorTest.report"

from .runtime import ResearchRuntime
from .schema import SECTIONS

APP_PATH = "/xujiayi/SingleFactorTest"


class ResearchService:
    """所有计算串行，避免 Matplotlib 及派生状态在线程间互相干扰。"""
    def __init__(self, root=None, runtime=None):
        self.runtime = runtime or ResearchRuntime(root)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="research")
        self.jobs = OrderedDict()
        self.lock = threading.Lock()

    def submit(self, kind, params):
        if kind not in ("prepare", "chart", "upload", "save"):
            raise ValueError("未知任务")
        params = dict(params)
        client = str(params.pop("client_id", "default"))[:100]
        import hashlib
        signature = hashlib.sha256(json.dumps([kind, params], sort_keys=True, allow_nan=False).encode()).hexdigest()
        identity = secrets.token_hex(12)
        with self.lock:
            for job_id, job in self.jobs.items():
                if job.get("client") == client and job.get("signature") == signature and job["status"] in ("queued", "running"):
                    return job_id
            # 同一浏览器的新参数替代尚未开始的旧请求。
            for job in self.jobs.values():
                if job.get("client") == client and job["status"] == "queued" and (kind == "prepare" or (kind == "chart" and job.get("chart_id") == params.get("chart_id"))):
                    job["status"] = "cancelled"
            if sum(j["status"] in ("queued", "running") for j in self.jobs.values()) >= 24:
                raise ValueError("计算队列已满，请稍后重试")
            while len(self.jobs) >= 64:
                old = next((k for k, v in self.jobs.items() if v["status"] in ("complete", "failed", "cancelled")), None)
                if old is None:
                    break
                del self.jobs[old]
            self.jobs[identity] = dict(status="queued", started=time.monotonic(), client=client,
                                       signature=signature, chart_id=params.get("chart_id"))
        self.pool.submit(self._work, identity, kind, params)
        return identity

    def _work(self, identity, kind, params):
        with self.lock:
            if identity not in self.jobs or self.jobs[identity]["status"] == "cancelled":
                return
            self.jobs[identity]["status"] = "running"
        print(f"START {kind} {params.get('chart_id', '')}", flush=True)
        try:
            if kind == "prepare":
                base_id, base = self.runtime.prepare(params)
                value = dict(base_id=base_id, **self.runtime.options(base))
            elif kind == "upload":
                value = self.runtime.inputs.upload(params["name"], params["csv"])
            elif kind == "save":
                value = self.runtime.inputs.save(params["factor_name"])
            else:
                value = self.runtime.render(params["base_id"], params["chart_id"], params.get("params", {}))
            with self.lock:
                self.jobs[identity].update(status="complete", value=value)
            print(f"DONE {kind} {params.get('chart_id', '')}", flush=True)
        except Exception as error:
            import traceback
            traceback.print_exc()
            with self.lock:
                self.jobs[identity].update(status="failed", error=str(error))

    def snapshot(self, identity):
        with self.lock:
            job = dict(self.jobs[identity])
        job["seconds"] = round(time.monotonic()-job.pop("started"), 1)
        job.pop("signature", None)
        job.pop("client", None)
        return job

    def cancel(self, client):
        with self.lock:
            for job in self.jobs.values():
                if job.get("client") == client and job["status"] == "queued":
                    job["status"] = "cancelled"


def create_server(root=None, host="127.0.0.1", port=8765, password=None, runtime=None,
                  certfile=None, keyfile=None):
    if host not in ("127.0.0.1", "localhost", "::1") and not password:
        raise ValueError("内网访问请先设置 SINGLE_FACTOR_PASSWORD 环境变量")
    if bool(certfile) != bool(keyfile):
        raise ValueError("HTTPS 需要同时指定证书和私钥")
    context = None
    if certfile:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile, keyfile)
    service = ResearchService(root, runtime)
    session = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            if "/api/jobs/" not in str(args):
                super().log_message(format, *args)

        def send(self, status, value, content_type="application/json; charset=utf-8", cookie=None):
            body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            for k, v in {"Content-Type": content_type, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"}.items():
                self.send_header(k, v)
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def authenticated(self):
            if not password:
                return True
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get("Cookie", ""))
                return secrets.compare_digest(cookie["research_session"].value, session)
            except (KeyError, ValueError):
                return False

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", APP_PATH, APP_PATH + "/"):
                return self.send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            if not self.authenticated():
                return self.send(401, dict(error="请先登录"))
            try:
                if path == "/api/config":
                    return self.send(200, dict(sections=SECTIONS, factors=service.runtime.factors()))
                if path.startswith("/api/jobs/"):
                    return self.send(200, service.snapshot(path.rsplit("/", 1)[-1]))
                if path == "/api/health":
                    return self.send(200, dict(status="ok"))
                self.send(404, dict(error="页面不存在"))
            except KeyError:
                self.send(404, dict(error="任务已过期，请重试"))
            except OSError as error:
                self.send(400, dict(error=str(error)))

        def do_POST(self):
            try:
                origin = self.headers.get("Origin")
                scheme = "https" if context else "http"
                if origin and origin != scheme + "://" + self.headers.get("Host", ""):
                    return self.send(403, dict(error="请求来源无效"))
                if "application/json" not in self.headers.get("Content-Type", ""):
                    return self.send(415, dict(error="需要 JSON 请求"))
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= (256 * 1024 * 1024 if self.path == "/api/upload" else 65536):
                    raise ValueError("请求大小无效")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("参数须为对象")
                if self.path == "/api/login":
                    if password and not secrets.compare_digest(str(data.get("password", "")).encode("utf-8"), password.encode("utf-8")):
                        time.sleep(.5)
                        return self.send(401, dict(error="密码错误"))
                    secure = "; Secure" if context else ""
                    return self.send(200, dict(ok=True), cookie=f"research_session={session}; HttpOnly; SameSite=Strict; Path=/{secure}")
                if not self.authenticated():
                    return self.send(401, dict(error="请先登录"))
                if self.path == "/api/cancel":
                    service.cancel(str(data.get("client_id", "")))
                    return self.send(200, dict(ok=True))
                kind = {"/api/prepare": "prepare", "/api/chart": "chart", "/api/upload": "upload", "/api/save": "save"}.get(self.path)
                if not kind:
                    return self.send(404, dict(error="接口不存在"))
                self.send(202, dict(job_id=service.submit(kind, data)))
            except (ValueError, TypeError) as error:
                self.send(400, dict(error=str(error)))

    class ResearchHTTPServer(ThreadingHTTPServer):
        request_queue_size = 64

    server = ResearchHTTPServer((host, port), Handler)
    if context:
        server.socket = context.wrap_socket(server.socket, server_side=True)
    server.daemon_threads = True
    server.service = service
    return server


PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>xujiayi SingleFactorTest</title><style>
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,"Microsoft YaHei",sans-serif;color:#172b42;background:#f3f6fa}header{position:sticky;top:0;z-index:3;background:#142c48;color:white;padding:18px 28px;display:flex;justify-content:space-between}h1{font-size:21px;margin:0}header span{font-size:14px;color:#bfd1e7}aside{position:fixed;top:74px;bottom:0;width:245px;padding:22px;background:white;border-right:1px solid #dce3ec;overflow:auto}main{margin-left:245px;padding:24px 28px;min-width:0}label{font-size:14px;color:#63748a;display:flex;flex-direction:column;gap:5px}select,input,button{font:inherit;font-size:14px;border:1px solid #c8d2df;border-radius:6px;padding:8px 10px;min-height:38px;background:white;color:#172b42;max-width:100%}select:focus,input:focus,button:focus-visible{outline:2px solid #7da5fa;outline-offset:2px}button{cursor:pointer}button.primary{background:#245eea;color:white;border-color:#245eea}button:disabled{opacity:.5;cursor:wait}aside label{margin-bottom:15px}aside button{width:100%}nav{margin-top:24px;display:grid;gap:12px}nav a{color:#63748a;text-decoration:none;font-size:14px}h2{font-size:20px;padding-top:12px;margin:12px 0 16px;scroll-margin-top:90px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.card{background:white;border:1px solid #dce3ec;border-radius:10px;overflow:hidden;min-width:0}.wide{grid-column:1/-1}.card-head{padding:14px 18px;display:flex;gap:12px;justify-content:space-between;align-items:center;border-bottom:1px solid #dce3ec}h3{font-size:16px;margin:0}.controls{padding:14px 18px;background:#edf0f4;display:flex;flex-wrap:wrap;gap:12px}.controls label{min-width:115px;flex:1;max-width:210px}.content{min-height:200px;padding:14px;overflow:auto;display:flex;align-items:center;justify-content:center}.content img{width:100%;height:auto;display:block}.content table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}.content th,.content td{padding:9px 12px;border-bottom:1px solid #dce3ec;text-align:right;white-space:nowrap}.content th{background:#f5f7fa}.content td:first-child,.content th:first-child{text-align:left}.state{font-size:13px;color:#63748a}.error{color:#ac2835}.status{font-size:14px;color:#63748a;margin:14px 0;overflow-wrap:anywhere}.login{max-width:400px;margin:16vh auto;padding:30px;background:white;border:1px solid #dce3ec;border-radius:12px}.login label{margin:20px 0}.hidden{display:none!important}section{margin-bottom:30px}#notice{margin:0 0 20px;padding:14px 18px;background:white;border-left:3px solid #245eea;font-size:14px;color:#63748a}@media(max-width:1050px){aside{position:static;width:auto;display:flex;gap:14px;flex-wrap:wrap;align-items:end}aside label{margin:0;width:150px}aside button{width:auto}nav{display:none}main{margin:0;padding:16px}.grid{grid-template-columns:1fr}header{position:static}}
</style></head><body><header><h1>xujiayi SingleFactorTest</h1><span>研究 / 诊断 / 组合跟踪</span></header>
<div id="login" class="login hidden"><h2>登录研究工作台</h2><label>访问密码<input id="password" type="password" autocomplete="current-password"></label><button class="primary" id="loginButton">登录</button><p id="loginError" class="error"></p></div>
<div id="workspace" class="hidden"><aside><div id="dropFactor" style="border:1px dashed #9aafcb;padding:12px;margin:16px 0"><label>上传或拖入 CSV<input id="factorFile" type="file" accept=".csv"></label><small>第一列为日期，其他列名为股票代码。缺失位置填 NaN。</small><p id="uploadStatus" class="status"></p><button id="saveFactor" disabled>因子合格入库</button></div><label>因子库<select id="factor"></select></label><label>因子方向<select id="direction"><option value="-1">−1 · 小值看多</option><option value="1">+1 · 大值看多</option></select></label><label>变换<select id="transform"><option>asinh</option><option>none</option><option>softsign</option><option>piecewise</option><option>rank_gaussian</option><option>yeo_johnson</option></select></label><label>行业 / 市值中性化<select id="neutralize"><option value="true">是</option><option value="false">否</option></select></label><label>标准化<select id="standardize"><option value="true">是</option><option value="false">否</option></select></label><button class="primary" id="prepare">加载因子</button><p id="status" class="status">请选择因子</p><nav id="nav"></nav></aside><main><p id="notice">选择因子并加载。修改灰色区域的参数后，仅更新对应图表；同组图表共用参数。</p><div id="sections"></div></main></div>
<style>.content.table-content{display:block}.table-content td:first-child,.table-content th:first-child{position:sticky;left:0;background:white;z-index:1}[hidden]{display:none!important}#domains{grid-row:span 2}section>.controls{margin-bottom:16px;border:1px solid #dce3ec;border-radius:8px}@media(max-width:1050px){#domains{grid-row:auto}}</style><script>
let config,baseId=null,domains={},generation=0;const cards=new Map(),groups={},timers={};
const $=id=>document.getElementById(id);const text=(tag,value)=>{const e=document.createElement(tag);e.textContent=value;return e};
const clientId=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2);
async function api(path,data){for(let attempt=0;attempt<4;attempt++){try{const r=await fetch(path,{signal:typeof AbortSignal.timeout==='function'?AbortSignal.timeout(15000):undefined,method:data?'POST':'GET',headers:data?{'Content-Type':'application/json'}:{},body:data?JSON.stringify({...data,client_id:clientId}):undefined});const v=await r.json();if(!r.ok){const e=new Error(v.error||'Request failed');e.noRetry=r.status<500;throw e}return v}catch(e){if(e.noRetry)throw e;if(attempt===3){e.network=true;throw e}await new Promise(r=>setTimeout(r,500*(attempt+1)))}}}
window.addEventListener('beforeunload',()=>navigator.sendBeacon('/api/cancel',new Blob([JSON.stringify({client_id:clientId})],{type:'application/json'})));
const renderQueue=[];let renderActive=false;
function render(c){if(!baseId||!c.dirty||c.pending||c.scheduled)return;c.scheduled=true;c.state.textContent='等待当前图表完成';renderQueue.push(c);pump()}
async function pump(){if(renderActive)return;while(renderQueue.length){const c=renderQueue.shift();c.scheduled=false;if(!c.visible||!c.dirty||!baseId)continue;renderActive=true;try{await renderNow(c)}finally{renderActive=false}return pump()}}

async function task(path,data,state){const {job_id}=await api(path,data);for(;;){await new Promise(r=>setTimeout(r,700));const s=await api('/api/jobs/'+job_id);if(s.status==='complete')return s.value;if(s.status==='failed')throw new Error(s.error);if(s.status==='cancelled')throw new Error('Superseded by a newer request');state?.((s.status==='queued'?'排队中':'计算中')+' · '+s.seconds+' 秒')}}
function options(el,list,selected){if(!list.length)list=[null];el.replaceChildren();for(const v of list){const o=text('option',v===true?'是':v===false?'否':String(v));o.value=JSON.stringify(v);el.append(o)}el.value=JSON.stringify(selected);if(el.selectedIndex<0)el.selectedIndex=0}
function values(holder){return Object.fromEntries([...holder.querySelectorAll('[data-param]')].map(e=>[e.dataset.param,e.tagName==='SELECT'?JSON.parse(e.value):Number(e.value)]))}
function dependencies(holder){const period=holder.querySelector('[data-param=period]');if(period)options(period,['Overall',...(domains.years||[])],JSON.parse(period.value));const p=values(holder),find=k=>holder.querySelector('[data-param="'+k+'"]');for(const k of ['long_group','short_group']){const e=find(k);if(e){options(e,Array.from({length:p.num_groups},(_,i)=>i+1),Math.min(p[k],p.num_groups));e.closest('label').hidden=(k==='long_group'&&p.construction==='short')||(k==='short_group'&&p.construction==='long')}}if(find('name')){const list=p.domain==='universe'?['equal']:(domains[p.domain]||[]);options(find('name'),list,p.name);find('name').closest('label').hidden=p.domain==='universe'}for(const k of ['industry_neutral','active_gross'])if(find(k))find(k).closest('label').hidden=p.strategy!=='enhanced';for(const k of ['hedge_method','hedge_window','hedge_min_periods'])if(find(k))find(k).closest('label').hidden=p.strategy!=='market_neutral'}
function controls(card){const box=document.createElement('div');box.className='controls';for(const [k,s]of Object.entries(card.controls)){const label=text('label',s.label),input=document.createElement(s.choices?'select':'input');input.dataset.param=k;if(s.choices)options(input,s.choices,s.default);else{input.type='number';input.value=s.default;input.min=s.min;input.step=s.step}label.append(input);box.append(label)}box.addEventListener('change',()=>{dependencies(box);clearTimeout(timers[card.id]);timers[card.id]=setTimeout(()=>{for(const id of card.group?groups[card.group]:[card.id]){const c=cards.get(id);c.version++;c.dirty=true;if(c.visible)render(c)}},350)});return box}
function formatCell(v,format){if(v==null)return '\u2014';if(typeof v!=='number')return String(v);if(format==='percent2')return v.toLocaleString('zh-CN',{style:'percent',minimumFractionDigits:2,maximumFractionDigits:2,useGrouping:false});if(format==='fixed3')return v.toFixed(3);if(format==='scientific3')return v.toExponential(3);return v.toLocaleString('zh-CN',{maximumFractionDigits:6})}
function showResult(container,r){container.classList.toggle('table-content',r.type==='table');container.replaceChildren();container.classList.remove('error');if(r.type==='image'){const img=document.createElement('img');img.src=r.src;img.alt='研究结果图';container.append(img);return}const t=document.createElement('table'),head=document.createElement('tr');head.append(text('th',''));r.columns.forEach(c=>head.append(text('th',c)));t.append(head);r.values.forEach((row,i)=>{const tr=document.createElement('tr');tr.append(text('td',r.index[i]));row.forEach((v,j)=>tr.append(text('td',formatCell(v,r.formats?.[j]))));t.append(tr)});container.append(t)}
async function renderNow(c){if(!baseId||!c.dirty||c.pending)return;c.dirty=false;c.pending=true;const token=generation,version=c.version;const holder=c.group?cards.get(groups[c.group][0]).controls:c.controls;try{const v=await task('/api/chart',{base_id:baseId,chart_id:c.id,params:values(holder)},s=>{if(token===generation&&version===c.version)c.state.textContent=s});if(token!==generation||version!==c.version)return;showResult(c.content,v.result);c.state.textContent=(v.cached?'已缓存':'完成')+' · '+v.seconds+' 秒'}catch(e){if(token===generation&&version===c.version){c.state.textContent=e.network?'连接中断':'计算失败';c.content.replaceChildren(text('p',e.network?'与服务连接中断，请点击更新重试':e.message));c.content.classList.add('error')}}finally{c.pending=false;if(c.dirty&&c.visible)render(c)}}
function build(){const observer=new IntersectionObserver(entries=>{for(const e of entries){const c=cards.get(e.target.id);c.visible=e.isIntersecting;if(c.visible)render(c)}},{rootMargin:'0px'});config.sections.forEach((s,i)=>{const section=document.createElement('section');section.id='section-'+i;section.append(text('h2',s.title));const link=text('a',s.title);link.href='#'+section.id;$('nav').append(link);const grid=document.createElement('div');grid.className='grid';for(const card of s.cards){const el=document.createElement('article');el.id=card.id;el.className='card'+(card.wide?' wide':'');const head=document.createElement('div');head.className='card-head';head.append(text('h3',card.title));const state=text('span','等待加载');state.className='state';head.append(state);const button=text('button','更新');button.onclick=()=>{const c=cards.get(card.id);c.dirty=true;c.version++;render(c)};head.append(button);el.append(head);const box=controls(card);if(Object.keys(card.controls).length){if(card.group==='cross')section.append(box);else el.append(box);}const content=text('div','加载因子后计算');content.className='content';el.append(content);const c={...card,el,controls:box,content,state,version:0,dirty:true,visible:false,pending:false};cards.set(card.id,c);if(card.group)(groups[card.group]??=[]).push(card.id);grid.append(el);observer.observe(el)}section.append(grid);$('sections').append(section)});for(const c of cards.values())dependencies(c.controls)}
async function init(){try{config=await api('/api/config');$('login').classList.add('hidden');$('workspace').classList.remove('hidden');$('factor').replaceChildren();for(const f of config.factors){const o=text('option',f);o.value=f;$('factor').append(o)}if(config.factors.includes('smart_money'))$('factor').value='smart_money';if(!cards.size)build()}catch(e){$('login').classList.remove('hidden');$('workspace').classList.add('hidden');$('loginError').textContent=e.message==='请先登录'?'':e.message}}
$('loginButton').onclick=async()=>{try{await api('/api/login',{password:$('password').value});$('password').value='';await init()}catch(e){$('loginError').textContent=e.message}};$('password').onkeydown=e=>{if(e.key==='Enter')$('loginButton').click()};
$('prepare').onclick=async()=>{generation++;baseId=null;renderQueue.length=0;for(const c of cards.values())c.scheduled=false;const current=generation;$('prepare').disabled=true;for(const c of cards.values()){c.version++;c.dirty=true;c.state.textContent='等待基础数据'}try{const v=await task('/api/prepare',{factor_name:$('factor').value,direction:Number($('direction').value),transform:$('transform').value,neutralize:$('neutralize').value==='true',standardize:$('standardize').value==='true'},s=>$('status').textContent=s);if(current!==generation)return;baseId=v.base_id;domains=v;for(const c of cards.values())dependencies(c.controls);$('status').textContent=v.start+' 至 '+v.end;$('notice').textContent='当前因子：'+$('factor').selectedOptions[0].textContent+'。基础数据已就绪，按需计算可见图表。';for(const c of cards.values())if(c.visible)render(c)}catch(e){$('status').textContent=e.message}finally{$('prepare').disabled=false}};
let uploadedFactor=null;
async function uploadFactor(file){if(!file||!file.name.toLowerCase().endsWith('.csv')){$('uploadStatus').textContent='请选择 CSV 文件';return}if(file.size>180*1024*1024){$('uploadStatus').textContent='CSV 不能超过 180 MB';return}$('factorFile').disabled=true;$('saveFactor').disabled=true;try{const bytes=await file.arrayBuffer();let csv;try{csv=new TextDecoder('utf-8',{fatal:true}).decode(bytes)}catch{csv=new TextDecoder('gb18030').decode(bytes)}const r=await task('/api/upload',{name:file.name,csv},s=>$('uploadStatus').textContent=s);uploadedFactor=r.factor_name;const option=text('option','上传：'+r.name);option.value=r.factor_name;$('factor').append(option);$('factor').value=r.factor_name;$('uploadStatus').textContent='已对齐 '+r.dates+' 个日期、'+r.stocks+' 只股票；尚未入库';$('saveFactor').disabled=false;$('prepare').click()}catch(e){$('uploadStatus').textContent=e.message}finally{$('factorFile').disabled=false}}
$('factorFile').onchange=e=>uploadFactor(e.target.files[0]);
$('dropFactor').ondragover=e=>e.preventDefault();
$('dropFactor').ondrop=e=>{e.preventDefault();if(!$('factorFile').disabled)uploadFactor(e.dataTransfer.files[0])};
$('saveFactor').onclick=async()=>{if(!uploadedFactor)return;$('saveFactor').disabled=true;try{const r=await task('/api/save',{factor_name:uploadedFactor},s=>$('uploadStatus').textContent=s);const o=text('option',r.name);o.value=r.name;$('factor').append(o);$('uploadStatus').textContent='已入库：'+r.name}catch(e){$('uploadStatus').textContent=e.message;$('saveFactor').disabled=false}};

init();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description="单因子研究工作台")
    parser.add_argument("--root", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--certfile", default=None)
    parser.add_argument("--keyfile", default=None)
    args = parser.parse_args()
    server = create_server(**vars(args), password=os.environ.get("SINGLE_FACTOR_PASSWORD"))
    scheme = "https" if args.certfile else "http"
    print(f"xujiayi SingleFactorTest: {scheme}://{args.host}:{server.server_port}{APP_PATH}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.service.pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
